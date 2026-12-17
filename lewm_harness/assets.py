"""Download the Push-T dataset and the released checkpoint (same steps as notebooks/LeWorldModel_PushT_Colab.ipynb)."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path


ARCHIVE = "pusht_expert_train.h5.zst"


def _unpack(archive: Path, dataset: Path) -> None:
    import h5py
    import zstandard
    partial = dataset.with_suffix(".partial")
    with archive.open("rb") as c, partial.open("wb") as out, zstandard.ZstdDecompressor().stream_reader(c) as r:
        shutil.copyfileobj(r, out, length=8 * 1024 * 1024)
    with h5py.File(partial, "r") as d:
        print("Dataset columns:", list(d.keys()))
    partial.replace(dataset)


def fetch_dataset(data_dir: Path, drive_dir: Path | None = None, save_to_drive: bool = False) -> Path:
    """Put pusht_expert_train.h5 on local disk. Sources, in order:
    1. already on local disk;
    2. a copy in `drive_dir` (env DRIVE_DATASET_DIR): the .h5.zst archive, else the unpacked .h5;
    3. the official download, quentinll/lewm-pusht on Hugging Face (as upstream's notebook does).
    With `save_to_drive` (env SAVE_DATASET_TO_DRIVE=1) a fresh download also copies the
    13 GB archive to `drive_dir`, so later sessions take step 2."""
    from huggingface_hub import hf_hub_download
    data_dir = Path(data_dir) / "datasets"
    data_dir.mkdir(parents=True, exist_ok=True)
    dataset = data_dir / "pusht_expert_train.h5"
    drive_dir = Path(drive_dir) if drive_dir else None
    if dataset.exists():
        source = "local disk"
    elif drive_dir and (drive_dir / ARCHIVE).exists():
        print(f"Copying {ARCHIVE} from Drive ({drive_dir})", flush=True)
        local = data_dir / ARCHIVE
        shutil.copyfile(drive_dir / ARCHIVE, local)
        _unpack(local, dataset)
        local.unlink()
        source = "Drive archive"
    elif drive_dir and (drive_dir / dataset.name).exists():
        import h5py
        print(f"Copying {dataset.name} from Drive ({drive_dir})", flush=True)
        partial = dataset.with_suffix(".partial")
        shutil.copyfile(drive_dir / dataset.name, partial)
        with h5py.File(partial, "r") as d:
            print("Dataset columns:", list(d.keys()))
        partial.replace(dataset)
        source = "Drive .h5"
    else:
        if drive_dir:
            print(f"No dataset in {drive_dir}; downloading the official copy.", flush=True)
        archive = Path(hf_hub_download("quentinll/lewm-pusht", ARCHIVE, repo_type="dataset", local_dir=data_dir))
        if save_to_drive and drive_dir:
            drive_dir.mkdir(parents=True, exist_ok=True)
            print(f"Saving {ARCHIVE} to {drive_dir} for later sessions", flush=True)
            shutil.copyfile(archive, drive_dir / (ARCHIVE + ".partial"))
            (drive_dir / (ARCHIVE + ".partial")).replace(drive_dir / ARCHIVE)
        _unpack(archive, dataset)
        archive.unlink()
        source = "official download (Hugging Face)"
    print(f"Dataset ready: {dataset} ({dataset.stat().st_size / 1e9:.2f} GB, from {source})")
    return dataset


def fetch_released_checkpoint() -> Path:
    """quentinll/lewm-pusht -> $STABLEWM_HOME/checkpoints/pusht/lewm (one 72 MB copy, skipped if present)."""
    import tempfile
    from huggingface_hub import hf_hub_download
    target = Path(os.environ["STABLEWM_HOME"]) / "checkpoints" / "pusht" / "lewm"
    if (target / "weights.pt").exists() and (target / "config.json").exists():
        return target
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("weights.pt", "config.json"):
            hf_hub_download("quentinll/lewm-pusht", name, local_dir=tmp)
        cfg = json.loads((Path(tmp) / "config.json").read_text())
        cfg["_target_"] = "jepa.JEPA"
        for key, value in {"predictor": "module.ARPredictor", "action_encoder": "module.Embedder",
                           "projector": "module.MLP", "pred_proj": "module.MLP"}.items():
            cfg[key]["_target_"] = value
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(tmp) / "weights.pt", target / "weights.pt")
        (target / "config.json").write_text(json.dumps(cfg, indent=2))
    return target
