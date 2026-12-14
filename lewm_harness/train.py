"""Training launcher for one grid cell, with resume.

Same model, loss, data pipeline and optimizer as le-wm's train.py at the pinned commit. The
only changes are the ones the plan asks for:
  * model size from configs/model/lewm_<size>.yaml
  * 25% runs see a fixed by-episode subset
  * every run gets the step budget of `reference_epochs` on the full data
  * Lightning `last.ckpt` every N steps under $LEWM_ROOT/runs/<run_id>/, resumed automatically
  * final weights saved as $STABLEWM_HOME/checkpoints/<run_id>/weights_final.pt for evaluation
"""
from __future__ import annotations

import json
import os
import sys
import time
from functools import partial
from pathlib import Path

from omegaconf import OmegaConf, open_dict

from . import data as hdata
from .runs import CONFIGS, Run, grid, lewm_root, upstream_dir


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


def build_cfg(run: Run, overrides: list[str] | None = None):
    from hydra import compose, initialize_config_dir

    g = grid()["train"]
    with initialize_config_dir(config_dir=str(upstream_dir() / "config" / "train"), version_base=None):
        cfg = compose(config_name="lewm", overrides=[
            f"data.dataset.name={g['dataset']}",
            f"loader.batch_size={g['batch_size']}",
            f"num_workers={loader_workers(g.get('num_workers', 'auto'))}",
            f"loader.prefetch_factor={g.get('prefetch_factor', 2)}",
            f"trainer.precision={g['precision']}",
            f"seed={run.seed}",
            f"output_model_name={run.id}",
            *(overrides or []),
        ], return_hydra_config=False)
    with open_dict(cfg):
        cfg.model = OmegaConf.load(CONFIGS / "model" / f"lewm_{run.size}.yaml")
        cfg.subdir = run.id
    return cfg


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

    g = grid()["train"]
    # timing / test runs (--max-steps) get their own folder so they never count as the real run
    if max_steps_override and not tag:
        tag = "timing"
    rid = run.id + (f"__{tag}" if tag else "")
    cfg = build_cfg(run, overrides)
    with open_dict(cfg):
        cfg.output_model_name = cfg.subdir = rid
    run_dir = lewm_root() / "runs" / rid
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---- data (as upstream), then the episode subset
    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    name = dataset_cfg.pop("name")
    dataset = swm.data.load_dataset(name, transform=None, cache_dir=os.environ.get("LOCAL_DATASET_DIR"), **dataset_cfg)
    n_episodes = len(dataset.lengths)
    n_clips_full = len(dataset)
    episodes = hdata.episode_subset(n_episodes, run.fraction, g["subset_seed"])
    n_clips = hdata.restrict_to_episodes(dataset, episodes)

    transforms = [get_img_preprocessor(source="pixels", target="pixels", img_size=cfg.img_size)]
    with open_dict(cfg):
        for col in cfg.data.dataset.keys_to_load:
            if not col.startswith("pixels"):
                transforms.append(get_column_normalizer(dataset, col, col))
        cfg.model.action_encoder.input_dim = cfg.data.dataset.frameskip * dataset.get_dim("action")
    dataset.transform = spt.data.transforms.Compose(*transforms)

    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train_set, val_set = spt.data.random_split(dataset, lengths=[cfg.train_split, 1 - cfg.train_split], generator=rnd_gen)
    loader_kw = OmegaConf.to_container(cfg.loader, resolve=True)
    if loader_kw.get("num_workers", 0) == 0:
        loader_kw.pop("persistent_workers", None)
        loader_kw.pop("prefetch_factor", None)
    train_dl = torch.utils.data.DataLoader(train_set, **loader_kw, shuffle=True, drop_last=True, generator=rnd_gen)
    val_dl = torch.utils.data.DataLoader(val_set, **loader_kw, shuffle=False, drop_last=False)

    full_max_steps = run.steps_mult * g["reference_epochs"] * hdata.steps_per_epoch(
        n_clips_full, cfg.train_split, cfg.loader.batch_size)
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
        cfg.trainer.max_epochs = max_epochs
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

    class StepTimer(Callback):
        """Seconds per optimizer step, measured after a 20-step warm-up."""
        def __init__(self):
            self.t0 = self.s0 = None
            self.sec_per_step = None
        def on_train_batch_end(self, trainer, *args):
            s = trainer.global_step
            if self.t0 is None and s >= 20:
                self.t0, self.s0 = time.time(), s
            elif self.t0 is not None and s > self.s0:
                self.sec_per_step = (time.time() - self.t0) / (s - self.s0)

    timer = StepTimer()
    ckpt_dir = run_dir / "lightning"
    callbacks = [
        timer,
        *([SaveCkptCallback(run_name=rid, cfg=cfg.model, epoch_interval=1)] if g.get("keep_epoch_weights") else []),
        ModelCheckpoint(dirpath=ckpt_dir, save_last=True, save_top_k=0,
                        every_n_train_steps=g["ckpt_every_n_steps"], save_on_train_epoch_end=True),
        SaveFinal(),
    ]
    info = {
        "run_id": rid, "size": run.size, "fraction": run.fraction, "train_seed": run.seed,
        "n_episodes_total": n_episodes, "n_episodes_used": int(len(episodes)),
        "n_clips_full": n_clips_full, "n_clips_used": n_clips,
        "steps_per_epoch": len(train_dl), "max_steps": max_steps, "max_epochs": max_epochs,
        "full_run_max_steps": full_max_steps, "steps_mult": run.steps_mult,
        "precision": str(cfg.trainer.precision), "precision_note": precision_note,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "n_params": sum(p.numel() for p in world_model.parameters()),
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
                         num_sanity_val_steps=1, logger=logger, enable_checkpointing=True,
                         default_root_dir=str(run_dir))
    last = ckpt_dir / "last.ckpt"
    resumed_from = None
    if last.exists():
        resumed_from = int(torch.load(last, map_location="cpu", weights_only=False)["global_step"])
        print(f"Resuming from {last} at step {resumed_from}", flush=True)
    pl.seed_everything(cfg.seed, workers=True)
    t0 = time.time()
    trainer.fit(module, train_dataloaders=train_dl, val_dataloaders=val_dl,
                ckpt_path=str(last) if last.exists() else None)
    done = {**info, "global_step": trainer.global_step, "seconds_this_session": round(time.time() - t0, 1),
            "resumed_from_step": resumed_from, "finished": trainer.global_step >= max_steps,
            "sec_per_step": timer.sec_per_step,
            "projected_full_run_hours": (round(timer.sec_per_step * full_max_steps / 3600, 2)
                                         if timer.sec_per_step else None)}
    (run_dir / "train_done.json").write_text(json.dumps(done, indent=2))
    if done["finished"] and g.get("delete_resume_ckpt_when_done") and last.exists():
        last.unlink()  # weights_final.pt is all evaluation needs
    return run_dir
