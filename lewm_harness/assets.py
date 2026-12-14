"""Download the Push-T dataset and the released checkpoint (same steps as notebooks/LeWorldModel_PushT_Colab.ipynb)."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path


def fetch_dataset(data_dir: Path) -> Path:
    import h5py
    import zstandard
    from huggingface_hub import hf_hub_download
    data_dir = Path(data_dir) / "datasets"
    data_dir.mkdir(parents=True, exist_ok=True)
    dataset = data_dir / "pusht_expert_train.h5"
    if not dataset.exists():
        archive = Path(hf_hub_download("quentinll/lewm-pusht", "pusht_expert_train.h5.zst",
                                       repo_type="dataset", local_dir=data_dir))
        partial = dataset.with_suffix(".partial")
        with archive.open("rb") as c, partial.open("wb") as out, zstandard.ZstdDecompressor().stream_reader(c) as r:
            shutil.copyfileobj(r, out, length=8 * 1024 * 1024)
        with h5py.File(partial, "r") as d:
            print("Dataset columns:", list(d.keys()))
        partial.replace(dataset)
        archive.unlink()
    print(f"Dataset ready: {dataset} ({dataset.stat().st_size / 1e9:.2f} GB)")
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
