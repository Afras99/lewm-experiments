"""Training launcher for one grid cell, with resume.

Same model, loss, data pipeline and optimizer as le-wm's train.py at the pinned commit. The
only changes are the ones the plan asks for:
  * model size from configs/model/lewm_<size>.yaml
  * a fixed by-episode split read from the repo (configs/split/pusht_split.json): the same
    validation episodes for every run, and the same 25% subset for every size and seed
  * a fixed number of gradient steps (configs/grid.yaml train.max_steps), the same for both fractions
  * Lightning `last.ckpt` every N steps and `epoch_end.ckpt` every epoch under
    $LEWM_ROOT/runs/<run_id>/ (Drive), resumed automatically from the newer one
  * final weights saved as $STABLEWM_HOME/checkpoints/<run_id>/weights_final.pt for evaluation
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from functools import partial
from pathlib import Path

from omegaconf import OmegaConf, open_dict

from . import data as hdata
from . import store
from . import timing as htiming
from .log import _commit
from .runs import CONFIGS, REPO, Run, grid, lewm_root, upstream_dir


def loader_workers(setting, cpus: int | None = None) -> int:
    """DataLoader workers. 'auto' = upstream's 6, capped at the CPUs this machine has.

    Workers only change how batches are produced, not which batches (the shuffle generator is
    seeded), so this does not change training.
    """
    if setting != "auto":
        return int(setting)
    if cpus is None:
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return max(1, min(6, cpus))


def loader_prefetch(setting, ram_gb: float | None = None) -> int:
    """Batches each worker prepares ahead. 'auto' = upstream's 3 when the machine has the RAM for
    it (Colab Pro L4/A100: 53+ GB), else 2 (a 12 GB free-Colab runtime was OOM-killed at 3).
    Like workers, this only changes how fast batches arrive, never which batches."""
    if setting != "auto":
        return int(setting)
    if ram_gb is None:
        try:
            ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
        except (ValueError, OSError, AttributeError):
            ram_gb = 0
    return 3 if ram_gb >= 24 else 2


def span(cfg) -> int:
    return int(cfg.data.dataset.num_steps) * int(cfg.data.dataset.frameskip)


def split_settings(cfg) -> dict:
    g = grid()["train"]
    return dict(span=span(cfg), seed=g["subset_seed"], val_fraction=g["val_fraction"],
                subset_fraction=min(f for f in grid()["data_fractions"]),
                batch_size=int(cfg.loader.batch_size), reference_epochs=g["reference_epochs"])


def split_path() -> Path:
    return REPO / grid()["train"]["split_file"]


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def load_lengths(cfg):
    """Episode lengths of the training dataset (opens the HDF5 file, reads no frames)."""
    import stable_pretraining  # noqa: F401  registers the ${eval:...} resolver le-wm's config uses
    import stable_worldmodel as swm
    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    name = dataset_cfg.pop("name")
    ds = swm.data.load_dataset(name, transform=None, cache_dir=os.environ.get("LOCAL_DATASET_DIR"), **dataset_cfg)
    import numpy as np
    return ds, np.asarray(ds.lengths, dtype=np.int64)


def make_split_file() -> dict:
    """Draw the split from the dataset, save it, and write max_steps into configs/grid.yaml."""
    cfg = build_cfg(Run("s1", 100, 0))
    _, lengths = load_lengths(cfg)
    settings = split_settings(cfg)
    path = split_path()
    if path.exists():
        split = hdata.load_split(path)
        hdata.check_split(split, lengths, **settings)
        print(f"{_rel(path)} already exists and matches the dataset.")
    else:
        split = hdata.make_split(lengths, **settings)
        hdata.save_split(split, path)
        print(f"Wrote {_rel(path)}")
    set_grid_max_steps(split["max_steps"])
    return split


def set_grid_max_steps(n: int) -> None:
    """Write train.max_steps into configs/grid.yaml in place (keeps the comments)."""
    import re
    p = CONFIGS / "grid.yaml"
    s = p.read_text()
    cur = grid()["train"].get("max_steps")
    if cur not in (None, n):
        raise RuntimeError(f"grid.yaml already has max_steps {cur}, the split gives {n}. "
                           "The step count is fixed for the study; check before changing it.")
    s2, k = re.subn(r"(?m)^(  max_steps: )\S+", rf"\g<1>{n}", s, count=1)
    if k != 1:
        raise RuntimeError("No 'max_steps:' line under train: in configs/grid.yaml")
    p.write_text(s2)


def build_cfg(run: Run, overrides: list[str] | None = None):
    from hydra import compose, initialize_config_dir

    g = grid()["train"]
    with initialize_config_dir(config_dir=str(upstream_dir() / "config" / "train"), version_base=None):
        cfg = compose(config_name="lewm", overrides=[
            f"data.dataset.name={g['dataset']}",
            f"loader.batch_size={g['batch_size']}",
            f"num_workers={loader_workers(g.get('num_workers', 'auto'))}",
            f"loader.prefetch_factor={loader_prefetch(g.get('prefetch_factor', 'auto'))}",
            f"trainer.precision={g['precision']}",
            f"seed={run.seed}",
            f"output_model_name={run.id}",
            *(overrides or []),
        ], return_hydra_config=False)
    with open_dict(cfg):
        cfg.model = OmegaConf.load(CONFIGS / "model" / f"lewm_{run.size}.yaml")
        cfg.subdir = run.id
    return cfg


def _quiet_forked_workers() -> None:
    """Stop lancedb's after-fork warning, which can deadlock a DataLoader worker.

    lancedb (imported by stable_worldmodel) registers an os.register_at_fork hook that warns
    once in every forked child. Lightning's rich progress bar redirects stdout through a rich
    console whose lock its render thread holds part of the time; a worker forked at that moment
    inherits the held lock, prints the warning through it and blocks forever (seen on Colab:
    a 300-step timing run stuck at step 0, GPU idle, worker stack in rich/console.py under
    lancedb/background_loop.py:_reset_after_fork). Silencing the warning in the parent, which
    the forked workers inherit, removes the print. Nothing else changes."""
    import warnings
    warnings.filterwarnings("ignore", message="lancedb fork support is experimental")
    try:
        import lancedb.background_loop as lbl
        lbl._FORK_WARNED = True
    except Exception:
        pass


def train(run: Run, overrides: list[str] | None = None, max_steps_override: int | None = None,
          tag: str | None = None) -> Path:
    sys.path.insert(0, str(upstream_dir()))
    import lightning as pl
    import stable_pretraining as spt
    import stable_worldmodel as swm
    import torch
    import hydra
    from lightning.pytorch.callbacks import Callback, ModelCheckpoint
    from module import SIGReg
    from train import lejepa_forward
    from utils import SaveCkptCallback, get_column_normalizer, get_img_preprocessor

    _quiet_forked_workers()
    g = grid()["train"]
    # timing / test runs (--max-steps) get their own folder so they never count as the real run
    if max_steps_override and not tag:
        tag = "timing"
    rid = run.id + (f"__{tag}" if tag else "")
    is_timing = tag == "timing"
    if is_timing:   # always start a timing run from scratch
        shutil.rmtree(lewm_root() / "runs" / rid, ignore_errors=True)
    cfg = build_cfg(run, overrides)
    with open_dict(cfg):
        cfg.output_model_name = cfg.subdir = rid
    # Seed python/numpy/torch (CPU+CUDA) before anything random is built: the model's weight
    # init and SIGReg's random projections use the global RNG. Upstream train.py never seeds
    # it, and seeding only before fit (as this harness did) left the init unseeded: two runs
    # with the same train seed started from different weights.
    pl.seed_everything(cfg.seed, workers=True)
    if g.get("deterministic"):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministic cuBLAS
    run_dir = lewm_root() / "runs" / rid
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---- data (as upstream), then the fixed by-episode split from the repo
    t_setup = time.time()
    # One-image-per-chunk copy of the dataset (lewm.py rechunk), if made on this machine: same
    # values, far less decompression per clip. Checked against the original file below.
    reference = None
    frames_file = None
    if g.get("frames_file"):
        from .rechunk import frames_path
        data_dir = Path(os.environ.get("LOCAL_DATASET_DIR") or os.environ["STABLEWM_HOME"]) / "datasets"
        cand = frames_path(data_dir / g["dataset"])
        if cand.exists():
            frames_file = cand.name
            reference, _ = load_lengths(cfg)                    # the original file
            with open_dict(cfg):
                cfg.data.dataset.name = frames_file
        else:
            print(f"NOTE: {cand.name} not found (run `lewm.py rechunk` once on this machine for faster reads); "
                  "using the original file.", flush=True)
    dataset, lengths = load_lengths(cfg)
    n_episodes = len(lengths)
    path = split_path()
    if not path.exists():
        if not max_steps_override:
            raise SystemExit(f"{_rel(path)} is missing. Run `lewm.py split` once and commit "
                             "the file (and the max_steps it writes into configs/grid.yaml).")
        print(f"NOTE: {_rel(path)} missing; drawing it now for this test run.", flush=True)
        make_split_file()
    split = hdata.load_split(path)
    hdata.check_split(split, lengths, **split_settings(cfg))
    if not max_steps_override and grid()["train"].get("max_steps") != split["max_steps"]:
        raise SystemExit(f"configs/grid.yaml train.max_steps ({grid()['train'].get('max_steps')}) does not "
                         f"match the split ({split['max_steps']}). Run `lewm.py split`.")
    episodes = hdata.train_episodes(split, run.fraction)
    train_idx = hdata.clip_indices_for(dataset.clip_indices, episodes)
    val_idx = hdata.clip_indices_for(dataset.clip_indices, split["val_episodes"])
    n_clips_full = len(dataset)
    n_clips = len(train_idx)

    transforms = [get_img_preprocessor(source="pixels", target="pixels", img_size=cfg.img_size)]
    with open_dict(cfg):
        for col in cfg.data.dataset.keys_to_load:
            if not col.startswith("pixels"):
                transforms.append(get_column_normalizer(dataset, col, col))
        cfg.model.action_encoder.input_dim = cfg.data.dataset.frameskip * dataset.get_dim("action")
    dataset.transform = spt.data.transforms.Compose(*transforms)
    # Faster pixel reads with identical samples (lewm_harness/fastio.py): read only the 4 frames
    # a clip uses instead of all 20 and dropping 16. Checked against upstream's read before training.
    strided = bool(g.get("strided_reads", False))
    if strided:
        from . import fastio
        fastio.patch_strided_reads()
        if reference is not None:
            reference.transform = dataset.transform
        n_checked = fastio.check_identical(dataset, n=16, seed=cfg.seed, reference=reference)
        src = f"{frames_file} vs the original file" if reference is not None else "the original file"
        print(f"strided_reads: on ({src}); {n_checked} clips identical to upstream's read", flush=True)

    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train_set = torch.utils.data.Subset(dataset, train_idx)
    val_set = torch.utils.data.Subset(dataset, val_idx)
    loader_kw = OmegaConf.to_container(cfg.loader, resolve=True)
    if loader_kw.get("num_workers", 0) == 0:
        loader_kw.pop("persistent_workers", None)
        loader_kw.pop("prefetch_factor", None)
    train_dl = torch.utils.data.DataLoader(train_set, **loader_kw, shuffle=True, drop_last=True, generator=rnd_gen)
    val_dl = torch.utils.data.DataLoader(val_set, **loader_kw, shuffle=False, drop_last=False)

    assert len(train_dl) == split["steps_per_epoch"][f"d{run.fraction:03d}"], "steps/epoch differ from the split file"
    full_max_steps = run.steps_mult * split["max_steps"]
    max_steps = full_max_steps
    if max_steps_override:
        max_steps = max_steps_override
    max_epochs = -(-max_steps // len(train_dl))
    # Every run keeps the grid precision so runs stay comparable. Pre-Ampere GPUs (T4) report
    # is_bf16_supported() == True but only emulate bf16, which is slower; record it, don't switch.
    precision_note = ""
    if (str(cfg.trainer.precision).startswith("bf16") and torch.cuda.is_available()
            and torch.cuda.get_device_capability()[0] < 8):
        precision_note = f"{torch.cuda.get_device_name()} has no native bf16; bf16 is emulated (slower, same numbers)"
        print("NOTE:", precision_note, flush=True)
    with open_dict(cfg):
        # Stop on steps only. A max_epochs cap can end a resumed run early: resuming from an
        # end-of-epoch checkpoint counts that epoch twice (seen in a CPU kill/resume test: 1056 of 1070).
        cfg.trainer.max_epochs = -1
        cfg.trainer.max_steps = max_steps

    # ---- model and module (as upstream)
    world_model = hydra.utils.instantiate(cfg.model)
    module = spt.Module(
        model=world_model,
        sigreg=SIGReg(**cfg.loss.sigreg.kwargs),
        forward=partial(lejepa_forward, cfg=cfg),
        optim={"model_opt": {"modules": "model", "optimizer": dict(cfg.optimizer),
                             "scheduler": {"type": "LinearWarmupCosineAnnealingLR"}, "interval": "epoch"}},
    )

    class SaveFinal(Callback):
        def on_train_end(self, trainer, pl_module):
            from stable_worldmodel.wm.utils import save_pretrained
            if trainer.is_global_zero:
                save_pretrained(pl_module.model, run_name=rid, config=cfg.model, filename="weights_final.pt")

    timer = htiming.make_step_timer(Callback, torch)
    ckpt_dir = run_dir / "lightning"
    if is_timing:
        callbacks = [timer]   # timing runs keep nothing: no checkpoints, no weights
    else:
        callbacks = [
            timer,
            *([SaveCkptCallback(run_name=rid, cfg=cfg.model, epoch_interval=1)] if g.get("keep_epoch_weights") else []),
            # every N steps: last.ckpt (a disconnect costs at most N steps)
            ModelCheckpoint(dirpath=ckpt_dir, save_last=True, save_top_k=0,
                            every_n_train_steps=g["ckpt_every_n_steps"], save_on_train_epoch_end=True),
            # every epoch: epoch_end.ckpt, overwritten each epoch (only the latest is kept)
            *([ModelCheckpoint(dirpath=ckpt_dir, filename="epoch_end", every_n_epochs=1, save_top_k=1,
                               save_on_train_epoch_end=True, enable_version_counter=False)]
              if g.get("ckpt_every_epoch", True) else []),
            SaveFinal(),
        ]
    info = {
        "run_id": rid, "size": run.size, "fraction": run.fraction, "train_seed": run.seed,
        "n_episodes_total": n_episodes, "n_episodes_used": int(len(episodes)),
        "n_val_episodes": len(split["val_episodes"]), "n_val_clips": len(val_idx),
        "split_file": _rel(path), "split_lengths_sha256_16": split["lengths_sha256_16"],
        "n_clips_full": n_clips_full, "n_clips_used": n_clips,
        "steps_per_epoch": len(train_dl), "max_steps": max_steps, "max_epochs": max_epochs,
        "full_run_max_steps": full_max_steps, "steps_mult": run.steps_mult,
        "precision": str(cfg.trainer.precision), "precision_note": precision_note,
        "num_workers": int(cfg.loader.num_workers), "deterministic": g.get("deterministic"),
        "strided_reads": strided, "frames_file": frames_file,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "n_params": sum(p.numel() for p in world_model.parameters()),
        "harness_commit": _commit(), "torch": torch.__version__, "machine": store.machine(),
    }
    (run_dir / "train_info.json").write_text(json.dumps(info, indent=2))
    OmegaConf.save(cfg, run_dir / "train_config.yaml")
    print(json.dumps(info, indent=2), flush=True)

    logger = False
    if g.get("wandb"):
        from lightning.pytorch.loggers import WandbLogger
        logger = WandbLogger(project="lewm-size-study", name=rid, id=rid, resume="allow",
                             save_dir=str(run_dir), config=info)
    trainer = pl.Trainer(**OmegaConf.to_container(cfg.trainer, resolve=True), callbacks=callbacks,
                         deterministic=g.get("deterministic") or None,
                         num_sanity_val_steps=1, logger=logger, enable_checkpointing=True,
                         default_root_dir=str(run_dir))
    resume, resumed_from = None, None
    for c in (ckpt_dir / "last.ckpt", ckpt_dir / "epoch_end.ckpt"):   # resume from the newer one
        if c.exists():
            step = int(torch.load(c, map_location="cpu", weights_only=False)["global_step"])
            if resumed_from is None or step > resumed_from:
                resume, resumed_from = c, step
    if resume:
        print(f"Resuming from {resume} at step {resumed_from}", flush=True)
    setup_seconds = time.time() - t_setup
    t0 = time.time()
    trainer.fit(module, train_dataloaders=train_dl, val_dataloaders=val_dl,
                ckpt_path=str(resume) if resume else None)
    done = {**info, "global_step": trainer.global_step, "seconds_this_session": round(time.time() - t0, 1),
            "setup_seconds": round(setup_seconds, 1),
            "resumed_from_step": resumed_from, "finished": trainer.global_step >= max_steps,
            **timer.summary(),
            "projected_full_run_hours": (round(timer.sec_per_step * full_max_steps / 3600, 2)
                                         if timer.sec_per_step else None)}
    (run_dir / "train_done.json").write_text(json.dumps(done, indent=2))
    if done["finished"] and g.get("delete_resume_ckpt_when_done"):
        for c in ("last.ckpt", "epoch_end.ckpt"):
            (ckpt_dir / c).unlink(missing_ok=True)   # weights_final.pt is all evaluation needs
    return run_dir
