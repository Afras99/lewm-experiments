"""The CLI as Colab runs it (subprocess, Colab's environment variables)."""
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def run(args, tmp_path, **env):
    e = {**os.environ, "LEWM_ROOT": str(tmp_path), "STABLEWM_HOME": str(tmp_path / "swm"),
         "LEWM_LOG": str(tmp_path / "EXPERIMENTS.md"), **env}
    return subprocess.run([sys.executable, str(REPO / "scripts" / "lewm.py"), *args], env=e,
                          capture_output=True, text=True, cwd=REPO)


def test_count_with_colab_matplotlib_backend(tmp_path):
    # Colab exports MPLBACKEND=module://matplotlib_inline..., which the study venv cannot load
    p = run(["count"], tmp_path, MPLBACKEND="module://matplotlib_inline.backend_inline")
    assert p.returncode == 0, p.stderr[-2000:]
    assert p.stdout.count(" OK ") == 4


def test_status_and_note(tmp_path):
    p = run(["status"], tmp_path)
    assert p.returncode == 0 and "s1_d025_t0" in p.stdout
    p = run(["note", "smoke test | ok"], tmp_path)
    assert p.returncode == 0
    log = (tmp_path / "EXPERIMENTS.md").read_text()
    assert "smoke test / ok" in log and log.count("| note |") == 1


def test_eval_rejects_bad_run_id(tmp_path):
    p = run(["eval", "s1_d25_t0"], tmp_path)
    assert p.returncode != 0 and "Not a run id" in p.stderr


def test_log_marks_uncommitted_harness():
    import re
    from lewm_harness.log import _commit
    assert re.fullmatch(r"[0-9a-f]{7,}(-dirty)?|-", _commit())
