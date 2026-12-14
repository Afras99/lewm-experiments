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
