import numpy as np
import pandas as pd
from lewm_harness import results


def fake(size, p, n=300, seeds=3, rng=np.random.default_rng(0)):
    rows = []
    for t in range(seeds):
        ok = rng.random(n) < p
        rows.append(pd.DataFrame({"size": size, "fraction": 100, "planner": "cem", "train_seed": t,
                                  "start_id": [f"s{i}" for i in range(n)], "success_evaluator": ok,
                                  "block_only_success": ok, "failure_type": np.where(ok, "success", "far")}))
    return pd.concat(rows)


def test_breaks_rule():
    results.N_BOOT = 500
    eps = pd.concat([fake("s4", 0.87), fake("s3", 0.85), fake("s2", 0.70), fake("s1", 0.40)])
    t = results.cell_table(eps)
    assert not t.set_index("size").loc["s3", "breaks"]
    assert t.set_index("size").loc["s2", "breaks"]
    assert results.breaking_size(t, 100, "cem") == "s2"


def _write_eval(root, run_id, planner, seed, ok):
    import json
    d = root / f"{run_id}__{planner}__e{seed}"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"run_id": run_id, "planner": planner, "eval_seed": seed}))
    pd.DataFrame({"episode": range(1, len(ok) + 1), "success_evaluator": ok, "block_only_success": ok,
                  "failure_type": ["success" if o else "far" for o in ok]}).to_csv(d / "episodes.csv", index=False)


def test_x2_control_is_its_own_cell(tmp_path):
    _write_eval(tmp_path, "s1_d100_t0", "cem", 42, [True] * 10)
    _write_eval(tmp_path, "s1_d100_t0_x2", "cem", 42, [False] * 10)
    eps = results.load_episodes(tmp_path)
    assert set(eps["size"]) == {"s1", "s1_x2"}
    assert eps[eps["size"] == "s1"]["success_evaluator"].all()


def test_incomplete_cell_is_flagged_not_nan():
    results.N_BOOT = 200
    eps = fake("s4", 0.8)
    eps = eps[~((eps["train_seed"] == 2) & (eps["start_id"] == "s0"))]   # one missing start state
    row = results.cell_table(eps).iloc[0]
    assert not row["complete"] and not np.isnan(row["success_%"])


def test_x2_control_gets_no_breaks_verdict():
    results.N_BOOT = 200
    x2 = fake("s2_x2", 0.40, seeds=1)
    t = results.cell_table(pd.concat([fake("s4", 0.9), fake("s2", 0.40), x2])).set_index("size")
    assert t.loc["s2", "breaks"] and t.loc["s2_x2", "vs_s4_hi"] < 0
    assert pd.isna(t.loc["s2_x2", "breaks"])


def test_start_split_counts_match_the_plan():
    from lewm_harness.data import load_split
    from lewm_harness.runs import REPO
    eps = results.load_episodes()
    t = results.start_split_table(eps, load_split(REPO / "configs/split/pusht_split.json"))
    assert "released" not in set(t["size"])
    n = {k: set(d["start_states"]) for k, d in t.groupby(["fraction", "training_set", "start_in_set"])}
    assert n == {(100, "100%", "yes"): {267}, (100, "100%", "no"): {33},
                 (100, "25%", "yes"): {64}, (100, "25%", "no"): {236},
                 (25, "25%", "yes"): {64}, (25, "25%", "no"): {236}}
