"""Run ids, paths and the experiment grid.

One training run  = one (size, data fraction, train seed), id like ``s1_d025_t0``.
One evaluation    = one (run, planner, eval seed),        id like ``s1_d025_t0__cem__e42``.

Everything heavy lives under LEWM_ROOT (Google Drive on Colab, a volume on RunPod):

    $LEWM_ROOT/
      swm/                      STABLEWM_HOME: checkpoints/<run_id>/weights_*.pt + config.json
      runs/<run_id>/            training: lightning/last.ckpt, train_config.yaml, train_done.json
      eval/<eval_id>/           evaluation: episodes.csv, states.npz, summary.json, eval_config.yaml

Small outputs (episodes.csv, summary.json) are also copied into the git repo under results/eval/.
"""
from __future__ import annotations

import itertools
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"


def grid() -> dict:
    return yaml.safe_load((CONFIGS / "grid.yaml").read_text())


def lewm_root() -> Path:
    root = os.environ.get("LEWM_ROOT")
    if not root:
        raise RuntimeError("Set LEWM_ROOT (e.g. /content/drive/MyDrive/lewm) before running.")
    return Path(root)


def upstream_dir() -> Path:
    """Checkout of lucas-maes/le-wm at the pinned commit (scripts/setup.sh creates it)."""
    return Path(os.environ.get("LEWM_UPSTREAM", REPO / "third_party" / "le-wm"))


@dataclass(frozen=True)
class Run:
    size: str
    fraction: int
    seed: int
    steps_mult: int = 1   # training-length control: s1_d100_t0_x2 trains for twice the steps

    @property
    def id(self) -> str:
        base = f"{self.size}_d{self.fraction:03d}_t{self.seed}"
        return base + (f"_x{self.steps_mult}" if self.steps_mult != 1 else "")

    @classmethod
    def parse(cls, run_id: str) -> "Run":
        parts = run_id.split("_")
        mult = int(parts[3][1:]) if len(parts) == 4 else 1
        return cls(parts[0], int(parts[1][1:]), int(parts[2][1:]), mult)

    @property
    def dir(self) -> Path:
        return lewm_root() / "runs" / self.id

    @property
    def checkpoint(self) -> str:
        """Name load_pretrained understands (relative to $STABLEWM_HOME/checkpoints)."""
        return f"{self.id}/weights_final.pt"


@dataclass(frozen=True)
class Eval:
    run_id: str        # a Run id, or "released"
    planner: str
    eval_seed: int

    @property
    def id(self) -> str:
        return f"{self.run_id}__{self.planner}__e{self.eval_seed}"

    @classmethod
    def parse(cls, eval_id: str) -> "Eval":
        run_id, planner, seed = eval_id.split("__")
        return cls(run_id, planner, int(seed[1:]))

    @property
    def dir(self) -> Path:
        return lewm_root() / "eval" / self.id

    @property
    def repo_dir(self) -> Path:
        return REPO / "results" / "eval" / self.id


def all_runs() -> list[Run]:
    g = grid()
    return [Run(s, f, t) for s, f, t in itertools.product(g["sizes"], g["data_fractions"], g["train_seeds"])]


def all_evals(include_released: bool = True) -> list[Eval]:
    g = grid()
    run_ids = ([g["released"]["run_id"]] if include_released else []) + [r.id for r in all_runs()]
    return [Eval(r, p, e) for r, p, e in itertools.product(run_ids, g["planners"], g["eval_seeds"])]
