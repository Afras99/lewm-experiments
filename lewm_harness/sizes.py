"""Parameter counts of S1-S4, built from configs/model/*.yaml with the upstream le-wm modules."""
from __future__ import annotations

import sys

from .runs import CONFIGS, upstream_dir

EXPECTED = {"s4": 18_034_478, "s3": 6_815_150, "s2": 3_285_870, "s1": 1_113_646}


def build(size: str, action_input_dim: int = 10):
    """Instantiate a size from its Hydra config (action input = 2 dims x frameskip 5 on Push-T)."""
    sys.path.insert(0, str(upstream_dir()))
    import hydra
    from omegaconf import OmegaConf
    cfg = OmegaConf.merge(OmegaConf.create({"img_size": 224, "history_size": 3, "embed_dim": 192}),
                          {"m": OmegaConf.load(CONFIGS / "model" / f"lewm_{size}.yaml")})
    cfg.m.action_encoder.input_dim = action_input_dim
    return hydra.utils.instantiate(cfg.m)


def counts() -> dict:
    out = {}
    for size in ["s4", "s3", "s2", "s1"]:
        m = build(size)
        out[size] = {"total": sum(p.numel() for p in m.parameters()),
                     **{k: sum(p.numel() for p in getattr(m, k).parameters())
                        for k in ["encoder", "predictor", "projector", "pred_proj", "action_encoder"]}}
    return out

