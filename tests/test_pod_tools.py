"""scripts/pod_tools: progress from a job log, and the recheck of a saved run."""
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from lewm_harness import sizes
from lewm_harness.runs import REPO, Run


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / "pod_tools" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _log(run, total, epoch, step):
    return (json.dumps({"run_id": run, "max_steps": total, "full_run_max_steps": total}, indent=2)
            + f"\n[Epoch 0/-1] step 50/13938 (3.5 it/s)\n[Epoch {epoch}/-1] step {step}/13938 (5.0 it/s)\n")


def test_progress_reads_the_step_total_from_the_log():
    p = _load("progress").progress
    assert "step 69,740 of 139,380 (50.0%), 69,640 left" in p(_log("s2_d100_t0", 139380, 5, 50))
    assert "s2_d100_t0_x2: step 139,430 of 278,760 (50.0%), 139,330 left" in p(_log("s2_d100_t0_x2", 278760, 10, 50))


def test_progress_uses_the_last_run_of_a_log():
    p = _load("progress").progress
    text = _log("s4_d025_t1", 139380, 9, 13900) + _log("s1_d100_t1", 139380, 0, 100)
    assert p(text).startswith("s1_d100_t1: step 100 of")
    assert p("setting up") == "no run has started in this log, errors 0"


def test_progress_after_a_crash_a_resume_and_the_end():
    p = _load("progress").progress
    assert p("setup\nTraceback (most recent call last):\n") == "no run has started in this log, errors 1"
    text = _log("s2_d100_t0", 139380, 5, 50)
    # Lightning does not restart the epoch timer after a resume inside an epoch, so the speed prints as 0.0
    resumed = p(text.replace("5.0 it/s", "0.0 it/s"))
    assert "step 69,740 of 139,380" in resumed and "time left is shown from the next epoch" in resumed
    assert p(text + "JOB DONE: train s2_d100_t0\n") == "s2_d100_t0: finished (139,380 steps), errors 0"


@pytest.mark.parametrize("run_id", ["s4_d025_t1", "s2_d100_t0_x2"])
def test_recheck_accepts_a_complete_run_and_names_what_is_wrong(run_id, tmp_path):
    import torch
    m, run = _load("recheck"), Run.parse(run_id)
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "runs").mkdir()
    steps = 278_760 if run_id.endswith("_x2") else 139_380
    done = {"run_id": run_id, "finished": True, "global_step": steps}
    (tmp_path / "runs" / "train_done.json").write_text(json.dumps(done))
    (tmp_path / "checkpoints" / "config.json").write_text("{}")
    weights = tmp_path / "checkpoints" / "weights_final.pt"
    torch.save({"w": torch.zeros(sizes.EXPECTED[run.size])}, weights)
    for d in (REPO / "results" / "eval").glob("released__*__e4[23]"):
        new = tmp_path / "evals" / d.name.replace("released", run_id)
        shutil.copytree(d, new)
        s = json.loads((d / "summary.json").read_text())
        s.update(run_id=run_id, eval_id=new.name)
        (new / "summary.json").write_text(json.dumps(s))
        states = tmp_path / "evals" / "states" / new.name / "states.npz"
        states.parent.mkdir(parents=True)
        states.touch()
    assert m.recheck(run, tmp_path) == []
    shutil.rmtree(tmp_path / "evals" / f"{run_id}__cem__e43")
    torch.save({"w": torch.full((sizes.EXPECTED[run.size],), float("nan"))}, weights)
    assert m.recheck(run, tmp_path) == ["weights: NaN or infinite values", f"{run_id}__cem__e43: missing"]
    (tmp_path / "runs" / "train_done.json").write_text(json.dumps({**done, "global_step": 69_690}))
    assert m.recheck(run, tmp_path)[0] == f"training: 69,690 steps, expected {steps:,}"


def test_recheck_reports_a_run_that_is_not_in_the_store(tmp_path):
    bad = _load("recheck").recheck(Run.parse("s1_d100_t1"), tmp_path)
    assert bad[:3] == ["training: train_done.json missing", "weights: config.json missing", "weights: weights_final.pt missing"]
    assert len(bad) == 7        # and the four evaluations
