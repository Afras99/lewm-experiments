"""Collect evaluations into tables, bootstrap intervals, and the pre-registered "breaks" rule.

Statistics (fixed before any result):
  * a cell = (size, data fraction, planner); its number = mean success over the 3 train seeds,
    each seed evaluated on the same 300 start states (eval seeds 42 + 43, 150 each)
  * 95% interval: bootstrap that resamples train seeds and start states together
  * comparisons with S4 are paired on start states
  * planning "breaks" at the largest size whose success is > 10 points below S4 at the same
    data fraction and planner, with the interval of the difference excluding zero
  * the S1 2x-steps control is its own cell (s1_x2), outside the "breaks" rule
  * a cell with a missing evaluation is marked complete = False (computed on what exists)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .runs import REPO, Eval, Run

N_BOOT = 10_000
BREAK_POINTS = 10.0


def load_episodes(results_dir=REPO / "results" / "eval") -> pd.DataFrame:
    frames = []
    for d in sorted(results_dir.glob("*__*__e*")):
        if not (d / "episodes.csv").exists():
            continue
        try:
            if Eval.parse(d.name).is_test:   # timing / smoke runs and short evals never enter tables
                continue
        except ValueError:
            print(f"Skipping {d.name}: not an eval id")
            continue
        s = json.loads((d / "summary.json").read_text())
        df = pd.read_csv(d / "episodes.csv")
        df["run_id"], df["planner"], df["eval_seed"] = s["run_id"], s["planner"], s["eval_seed"]
        if s["run_id"] == "released":
            df["size"], df["fraction"], df["train_seed"] = "released", 100, -1
        else:
            r = Run.parse(s["run_id"])
            # the S1 2x-steps control is its own cell ("s1_x2"), never pooled with the s1 runs
            size = r.size + (f"_x{r.steps_mult}" if r.steps_mult != 1 else "")
            df["size"], df["fraction"], df["train_seed"] = size, r.fraction, r.seed
        df["start_id"] = df["eval_seed"].astype(str) + ":" + df["episode"].astype(str)
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _matrix(df: pd.DataFrame, metric: str) -> tuple[np.ndarray, list]:
    """(n_train_seeds, n_start_states) matrix of 0/1 outcomes for one cell."""
    m = df.pivot_table(index="train_seed", columns="start_id", values=metric, aggfunc="first")
    return m.to_numpy(dtype=float), list(m.columns)


def bootstrap_cell(df: pd.DataFrame, metric="success_evaluator", rng=None):
    rng = rng or np.random.default_rng(0)
    m, _ = _matrix(df, metric)
    s, n = m.shape
    seeds = rng.integers(0, s, (N_BOOT, s))
    starts = rng.integers(0, n, (N_BOOT, n))
    # nanmean: a seed missing some start states (incomplete eval) must not turn the cell into NaN;
    # cell_table flags such cells as incomplete
    boot = np.array([np.nanmean(m[seeds[b]][:, starts[b]]) for b in range(N_BOOT)]) * 100
    return np.nanmean(m) * 100, np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def bootstrap_diff(a: pd.DataFrame, ref: pd.DataFrame, metric="success_evaluator", rng=None):
    """a minus ref, paired on start states; train seeds resampled independently."""
    rng = rng or np.random.default_rng(0)
    ma, ca = _matrix(a, metric)
    mr, cr = _matrix(ref, metric)
    common = [c for c in ca if c in set(cr)]
    ma, mr = ma[:, [ca.index(c) for c in common]], mr[:, [cr.index(c) for c in common]]
    n = len(common)
    diffs = np.empty(N_BOOT)
    for b in range(N_BOOT):
        st = rng.integers(0, n, n)
        diffs[b] = (np.nanmean(ma[rng.integers(0, len(ma), len(ma))][:, st])
                    - np.nanmean(mr[rng.integers(0, len(mr), len(mr))][:, st]))
    return (np.nanmean(ma) - np.nanmean(mr)) * 100, np.percentile(diffs, 2.5) * 100, np.percentile(diffs, 97.5) * 100


def cell_table(eps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (size, frac, planner), df in eps.groupby(["size", "fraction", "planner"]):
        row = {"size": size, "fraction": frac, "planner": planner,
               "train_seeds": df["train_seed"].nunique(), "start_states": df["start_id"].nunique(),
               # every train seed evaluated on every start state of the cell
               "complete": bool(len(df.drop_duplicates(["train_seed", "start_id"]))
                                == df["train_seed"].nunique() * df["start_id"].nunique())}
        for metric, name in [("success_evaluator", "success"), ("block_only_success", "block_only")]:
            mean, lo, hi = bootstrap_cell(df, metric)
            row.update({f"{name}_%": round(mean, 1), f"{name}_lo": round(lo, 1), f"{name}_hi": round(hi, 1)})
        ref = eps[(eps["size"] == "s4") & (eps["fraction"] == frac) & (eps["planner"] == planner)]
        if size != "s4" and len(ref):
            d, lo, hi = bootstrap_diff(df, ref)
            row.update({"vs_s4": round(d, 1), "vs_s4_lo": round(lo, 1), "vs_s4_hi": round(hi, 1),
                        "breaks": bool(d < -BREAK_POINTS and hi < 0)})
        fails = df.loc[~df["success_evaluator"].astype(bool), "failure_type"].value_counts()
        for t, c in fails.items():
            row[f"fail_{t}"] = int(c)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["planner", "fraction", "size"], ascending=[True, False, True])


def breaking_size(table: pd.DataFrame, fraction: int, planner: str):
    """Largest size that breaks under the pre-registered rule, or None."""
    if "breaks" not in table:
        return None
    t = table[(table["fraction"] == fraction) & (table["planner"] == planner) & table["breaks"].astype("boolean").fillna(False).astype(bool)]
    for s in ["s3", "s2", "s1"]:
        if s in set(t["size"]):
            return s
    return None


def write_tables(out_dir=REPO / "results" / "tables") -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    eps = load_episodes()
    if eps.empty:
        print("No evaluations found under results/eval/.")
        return eps
    table = cell_table(eps)
    table.to_csv(out_dir / "cells.csv", index=False)
    (out_dir / "cells.md").write_text(table.to_markdown(index=False))
    per_eval = (eps.groupby(["run_id", "planner", "eval_seed"])
                .agg(success=("success_evaluator", "mean"), block_only=("block_only_success", "mean"),
                     episodes=("episode", "count")).reset_index())
    per_eval[["success", "block_only"]] *= 100
    per_eval.round(1).to_csv(out_dir / "per_eval.csv", index=False)
    print(table.to_markdown(index=False))
    return table
