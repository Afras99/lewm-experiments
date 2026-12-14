"""Run and eval ids, including test runs (timing, smoke) that must never count as real results."""
import json

import pandas as pd
import pytest

from lewm_harness.runs import Eval, Run


@pytest.mark.parametrize("rid", ["s1_d025_t0", "s4_d100_t2", "s1_d100_t0_x2",
                                 "s1_d025_t0__smoke", "s1_d100_t0__timing", "s1_d100_t0_x2__resumetest"])
def test_run_round_trip(rid):
    r = Run.parse(rid)
    assert r.id == rid
    assert r.checkpoint == f"{rid}/weights_final.pt"   # a test run evaluates its own weights


def test_test_runs_are_flagged():
    assert Run.parse("s1_d025_t0__smoke").is_test
    assert not Run.parse("s1_d025_t0").is_test
    assert Run.parse("s1_d025_t0__smoke").base == Run.parse("s1_d025_t0")


@pytest.mark.parametrize("bad", ["s1", "s1_d025", "x1_d025_t0", "s1_d25_t0", "s1_d025_t0_y2", "s1_d025_t0__"])
def test_bad_run_ids_raise(bad):
    with pytest.raises(ValueError):
        Run.parse(bad)


@pytest.mark.parametrize("e", [
    Eval("s1_d100_t0_x2", "cem_rate_matched", 43),
    Eval("released", "cem", 42),
    Eval("s1_d025_t0__smoke", "cem", 99),
    Eval("released", "cem_rate_matched", 99, "n3"),
    Eval("s1_d025_t0__smoke", "cem_rate_matched", 7, "n3"),
])
def test_eval_round_trip(e):
    assert Eval.parse(e.id) == e


def test_eval_test_flag():
    assert Eval("released", "cem", 42, "n3").is_test
    assert Eval("s1_d025_t0__smoke", "cem", 42).is_test
    assert not Eval("released", "cem", 42).is_test
    assert not Eval("s1_d025_t0", "cem_rate_matched", 43).is_test


def _write_eval(root, e, ok):
    d = root / e.id
    d.mkdir(parents=True)
    pd.DataFrame({"episode": [1, 2], "success_evaluator": ok, "block_only_success": ok,
                  "failure_type": ["success" if o else "far" for o in ok]}).to_csv(d / "episodes.csv", index=False)
    (d / "summary.json").write_text(json.dumps({"run_id": e.run_id, "planner": e.planner, "eval_seed": e.eval_seed}))


def test_tables_skip_test_evals(tmp_path):
    from lewm_harness.results import load_episodes
    _write_eval(tmp_path, Eval("s1_d025_t0", "cem", 42), [True, False])
    _write_eval(tmp_path, Eval("s1_d025_t0__smoke", "cem", 42), [True, True])
    _write_eval(tmp_path, Eval("released", "cem", 42, "n2"), [True, True])
    eps = load_episodes(tmp_path)
    assert set(eps["run_id"]) == {"s1_d025_t0"} and len(eps) == 2


def test_eval_tag_for_short_evals():
    from lewm_harness.runs import eval_tag
    assert eval_tag(None, None, 150) == ""
    assert eval_tag(150, None, 150) == ""
    assert eval_tag(3, None, 150) == "n3"
    assert eval_tag(3, "smoke", 150) == "smoke"
