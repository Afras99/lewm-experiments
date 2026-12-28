"""Collect evaluations into tables, bootstrap intervals, and the pre-registered "breaks" rule.

Statistics (fixed before any result):
  * a cell = (size, data fraction, planner); its number = mean success over the 3 train seeds,
    each seed evaluated on the same 300 start states (eval seeds 42 + 43, 150 each)
  * 95% interval: bootstrap that resamples train seeds and start states together
  * comparisons with S4 are paired on start states
  * planning "breaks" at the largest size whose success is > 10 points below S4 at the same
    data fraction and planner, with the interval of the difference excluding zero
  * a 2x-steps control is its own cell (s1_x2, s2_x2), outside the "breaks" rule
  * a cell with a missing evaluation is marked complete = False (computed on what exists)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .data import load_split, train_episodes
from .runs import REPO, Eval, Run, grid

N_BOOT = 10_000
BREAK_POINTS = 10.0
BREAK_SIZES = ("s3", "s2", "s1")    # largest first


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
            # a 2x-steps control is its own cell ("s1_x2"), never pooled with the runs of its size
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
                        # the rule covers S1-S3 only: no verdict for the released model or a 2x control
                        "breaks": bool(d < -BREAK_POINTS and hi < 0) if size in BREAK_SIZES else None})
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
    for s in BREAK_SIZES:
        if s in set(t["size"]):
            return s
    return None


def start_split_table(eps: pd.DataFrame, split: dict) -> pd.DataFrame:
    """Success by whether the start state comes from an episode of a training set, or not.

    Upstream draws starts from the whole dataset. Of the 300 starts, 267 are from the 100% training
    episodes (the other 33 are validation episodes) and 64 from the 25% subset. Column `training_set`:
      * 100% runs, "100%": trained on those 267, not on the 33
      * 25% runs, "25%": trained on those 64, not on the 236
      * 100% runs, "25%": the same 64 / 236 starts for runs that did not train on the subset only. It
        shows how much easier the 64 are by themselves; compare the 25% runs with it
    The released model is left out: it was trained on another split."""
    eps = eps[eps["size"] != "released"]
    parts = []
    for frac, train_set in [(100, 100), (100, 25), (25, 25)]:
        df = eps[eps["fraction"] == frac] if len(eps) else eps
        if len(df):
            inside = df["dataset_episode"].isin(train_episodes(split, train_set))
            parts.append(df.assign(training_set=f"{train_set}%", start_in_set=np.where(inside, "yes", "no")))
    if not parts:
        return pd.DataFrame()
    keys = ["planner", "fraction", "training_set", "size", "start_in_set"]
    t = (pd.concat(parts).groupby(keys)
         .agg(train_seeds=("train_seed", "nunique"), start_states=("start_id", "nunique"),
              success=("success_evaluator", "mean"), block_only=("block_only_success", "mean")).reset_index())
    t[["success", "block_only"]] = (t[["success", "block_only"]] * 100).round(1)
    return (t.rename(columns={"success": "success_%", "block_only": "block_only_%"})
            .sort_values(keys, ascending=[True, False, True, True, False]))


def write_tables(out_dir=REPO / "results" / "tables") -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    eps = load_episodes()
    if eps.empty:
        print("No evaluations found under results/eval/.")
        return eps
    table = cell_table(eps)
    table.to_csv(out_dir / "cells.csv", index=False)
    (out_dir / "cells.md").write_text(table.to_markdown(index=False))
    starts = start_split_table(eps, load_split(REPO / grid()["train"]["split_file"]))
    if not starts.empty:
        starts.to_csv(out_dir / "start_split.csv", index=False)
        (out_dir / "start_split.md").write_text(starts.to_markdown(index=False))
    per_eval = (eps.groupby(["run_id", "planner", "eval_seed"])
                .agg(success=("success_evaluator", "mean"), block_only=("block_only_success", "mean"),
                     episodes=("episode", "count")).reset_index())
    per_eval[["success", "block_only"]] *= 100
    per_eval.round(1).to_csv(out_dir / "per_eval.csv", index=False)
    print(table.to_markdown(index=False))
    if not starts.empty:
        print("\nBy start state (from an episode of that training set, or not):\n")
        print(starts.to_markdown(index=False))
    return table
