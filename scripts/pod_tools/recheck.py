"""Recheck finished runs from the shared store: trained for the planned steps, weights load, right size,
no broken values, four complete evaluations. Prints the GPU and commit of each run, to compare by eye.

    LEWM_STORE=<hf user>/<bucket> python scripts/pod_tools/recheck.py s4_d025_t1 s2_d100_t0_x2

Downloads each run's train_done.json, checkpoints/ and evals/ to a temporary folder; changes nothing in the store.
Evaluations are compared with the released checkpoint's in results/eval (same starts and planner settings).
"""
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import pandas as pd  # noqa: E402

from lewm_harness.runs import Eval, Run, grid  # noqa: E402
from lewm_harness.sizes import EXPECTED  # noqa: E402

STARTS = ["dataset_episode", "start_step"]


def training_record(folder: Path) -> dict:
    f = folder / "train_done.json"
    return json.loads(f.read_text()) if f.exists() else {}


def check_training(folder: Path, run: Run) -> list[str]:
    """The run trained for its planned number of steps (twice the grid's for a 2x control)."""
    d = training_record(folder)
    if not d:
        return ["training: train_done.json missing"]
    steps = run.steps_mult * grid()["train"]["max_steps"]
    ok = {
        f"run id {d['run_id']}": d["run_id"] == run.id,
        "not finished": d["finished"],
        f"{d['global_step']:,} steps, expected {steps:,}": d["global_step"] == steps,
    }
    return [f"training: {k}" for k, v in ok.items() if not v]


def check_weights(folder: Path, run: Run) -> list[str]:
    import torch
    missing = [f for f in ("config.json", "weights_final.pt") if not (folder / f).exists()]
    if missing:
        return [f"weights: {f} missing" for f in missing]
    json.loads((folder / "config.json").read_text())
    w = torch.load(folder / "weights_final.pt", map_location="cpu", weights_only=False)
    tensors = [v for v in (w if isinstance(w, dict) else w.state_dict()).values() if torch.is_tensor(v)]
    n = sum(v.numel() for v in tensors)
    bad = []
    # the file also holds a few buffers (batch-norm statistics), so it is slightly above the parameter count
    if not EXPECTED[run.size] <= n <= 1.02 * EXPECTED[run.size]:
        bad.append(f"weights: {n:,} values, expected about {EXPECTED[run.size]:,}")
    if any(v.is_floating_point() and not torch.isfinite(v).all() for v in tensors):
        bad.append("weights: NaN or infinite values")
    return bad


def check_eval(folder: Path, ev: Eval, reference: Path) -> list[str]:
    d = folder / ev.id
    if not (d / "episodes.csv").exists() or not (d / "summary.json").exists():
        return [f"{ev.id}: missing"]
    a, b = pd.read_csv(d / "episodes.csv"), pd.read_csv(reference / "episodes.csv")
    s, q = json.loads((d / "summary.json").read_text()), json.loads((reference / "summary.json").read_text())
    ok = {
        "episodes": list(a["episode"]) == list(b["episode"]),
        "columns": list(a) == list(b),
        "start states": a[STARTS].values.tolist() == b[STARTS].values.tolist(),
        "planner settings": s["planner_config"] == q["planner_config"],
        "upstream commit": s["upstream_commit"] == q["upstream_commit"],
        "ids": s["eval_id"] == ev.id and s["run_id"] == ev.run_id,
        "success rate": abs(a["success_evaluator"].mean() * 100 - s["success_rate"]) < 1e-6,
        "state vs evaluator": s["state_vs_evaluator_mismatches"] == 0,
        "states.npz": (folder / "states" / ev.id / "states.npz").exists(),
    }
    return [f"{ev.id}: {k}" for k, v in ok.items() if not v]


def recheck(run: Run, folder: Path) -> list[str]:
    g = grid()
    bad = check_training(folder / "runs", run) + check_weights(folder / "checkpoints", run)
    for p in g["planners"]:
        for e in g["eval_seeds"]:
            bad += check_eval(folder / "evals", Eval(run.id, p, e), Eval("released", p, e).repo_dir)
    return bad


if __name__ == "__main__":
    from lewm_harness import store
    if not sys.argv[1:] or not store.bucket():
        sys.exit(__doc__)
    failed = False
    for run in map(Run.parse, sys.argv[1:]):
        with tempfile.TemporaryDirectory() as t:
            store._hf("sync", store._uri("runs", run.id), Path(t) / "runs", "--include", "train_done.json")
            for part in ("checkpoints", "evals"):
                store._hf("sync", store._uri(part, run.id), Path(t) / part)
            bad = recheck(run, Path(t))
            d = training_record(Path(t) / "runs")
        failed |= bool(bad)
        print(f"{run.id}: " + ("OK" if not bad else "NOT OK: " + "; ".join(bad))
              + f" ({d.get('gpu')}, commit {d.get('harness_commit')})", flush=True)
    sys.exit(failed)
