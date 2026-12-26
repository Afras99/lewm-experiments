"""The shared store against a fake `hf` that keeps the bucket in a local folder."""
import json
import os
import stat
import sys
import time

import pytest

from lewm_harness import log, store, timing
from lewm_harness.runs import Run

FAKE_HF = r'''#!{py}
import fnmatch, os, shutil, sys
from pathlib import Path
root = Path({root!r})
loc = lambda s: root / s[len("hf://buckets/"):] if s.startswith("hf://buckets/") else Path(s)
a = sys.argv[1:]
if a[0] == "buckets":                       # hf buckets cp SRC DST
    src, dst = loc(a[2]), loc(a[3])
    if not src.exists(): sys.exit("not found")
    dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy(src, dst); sys.exit()
src, dst, opts = loc(a[1]), loc(a[2]), a[3:]   # hf sync SRC DST
inc = [opts[i + 1] for i, o in enumerate(opts) if o == "--include"]
exc = [opts[i + 1] for i, o in enumerate(opts) if o == "--exclude"]
ok = lambda p: not any(fnmatch.fnmatchcase(p, e) for e in exc) and (not inc or any(fnmatch.fnmatchcase(p, i) for i in inc))
ls = lambda d: {{str(p.relative_to(d)) for p in d.rglob("*") if p.is_file() and ok(str(p.relative_to(d)))}} if d.exists() else set()
for f in ls(src):
    (dst / f).parent.mkdir(parents=True, exist_ok=True); shutil.copy(src / f, dst / f)
if "--delete" in opts:
    for f in ls(dst) - ls(src): (dst / f).unlink()
'''


@pytest.fixture
def bucket(tmp_path, monkeypatch):
    root = tmp_path / "remote"
    exe = tmp_path / "bin" / "hf"
    exe.parent.mkdir()
    exe.write_text(FAKE_HF.format(py=sys.executable, root=str(root)))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{exe.parent}:{os.environ['PATH']}")
    monkeypatch.setenv("LEWM_STORE", "me/study")
    return root / "me/study"


def use(monkeypatch, tmp_path, name):
    """Become another machine with its own empty disk."""
    monkeypatch.setenv("RUNPOD_POD_ID", name)
    monkeypatch.setenv("LEWM_ROOT", str(tmp_path / name))
    monkeypatch.setenv("STABLEWM_HOME", str(tmp_path / name / "swm"))
    monkeypatch.setenv("LEWM_LOG", str(tmp_path / name / "log.md"))


def write(p, text):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


RUN = Run("s1", 25, 0)


def test_new_pod_resumes_then_finished_run_is_collected(bucket, tmp_path, monkeypatch):
    use(monkeypatch, tmp_path, "podA")
    with store.session(RUN):
        write(RUN.dir / "lightning/last.ckpt", "step500")
    use(monkeypatch, tmp_path, "podB")      # podA is gone; its claim was released on exit
    with store.session(RUN):
        assert (RUN.dir / "lightning/last.ckpt").read_text() == "step500"
        (RUN.dir / "lightning/last.ckpt").unlink()
        write(tmp_path / "podB/swm/checkpoints" / RUN.id / "weights_final.pt", "w")
        write(RUN.dir / "train_done.json", json.dumps({"finished": True}))
    assert not (bucket / "runs" / RUN.id / "lightning/last.ckpt").exists()
    use(monkeypatch, tmp_path, "colab")
    monkeypatch.setattr(log, "LOG", tmp_path / "EXPERIMENTS.md")
    monkeypatch.setattr(timing, "TIMING_DIR", tmp_path / "timing")
    store.collect()
    assert (tmp_path / "colab/swm/checkpoints" / RUN.checkpoint).read_text() == "w"
    assert store._finished(RUN.dir)


def test_run_claimed_by_a_live_pod_is_refused(bucket, tmp_path, monkeypatch):
    use(monkeypatch, tmp_path, "podA")
    store.claim(RUN.id, settle_seconds=0)
    use(monkeypatch, tmp_path, "podB")
    with pytest.raises(SystemExit, match="podA"):
        store.claim(RUN.id, settle_seconds=0)
    later = time.time() + 60 * store.CLAIM_MINUTES + 1      # podA died without releasing it
    monkeypatch.setattr(store.time, "time", lambda: later)
    store.claim(RUN.id, settle_seconds=0)


def test_crash_in_training_still_saves_and_releases(bucket, tmp_path, monkeypatch):
    use(monkeypatch, tmp_path, "podA")
    with pytest.raises(ValueError):
        with store.session(RUN):
            write(RUN.dir / "lightning/last.ckpt", "step500")
            raise ValueError("boom")
    assert (bucket / "runs" / RUN.id / "lightning/last.ckpt").exists()
    assert json.loads((bucket / "runs" / RUN.id / "claim.json").read_text())["released"]


def test_logs_of_parallel_pods_merge_once(bucket, tmp_path, monkeypatch):
    for pod, line in (("podA", "| 2026-12-24 02:00 | train | a |"), ("podB", "| 2026-12-24 01:00 | train | b |")):
        use(monkeypatch, tmp_path, pod)
        write(tmp_path / pod / "log.md", log.HEADER + line + "\n")
        store.push_logs()
    monkeypatch.setattr(log, "LOG", tmp_path / "EXPERIMENTS.md")
    monkeypatch.setattr(timing, "TIMING_DIR", tmp_path / "timing")
    store.collect()
    store.collect()
    rows = [ln for ln in log.LOG.read_text().splitlines() if ln.startswith("| 20")]
    assert [r.split("|")[3].strip() for r in rows] == ["b", "a"]


def test_fast_copy_is_shared(bucket, tmp_path):
    f = tmp_path / "x.frames.h5"
    assert not store.pull_frames(f)
    write(f, "frames")
    store.push_frames(f)
    f.unlink()
    assert store.pull_frames(f) and f.read_text() == "frames"


def test_check_reads_back_and_reports_a_broken_store(bucket, tmp_path, monkeypatch):
    use(monkeypatch, tmp_path, "podA")
    store.check()
    monkeypatch.setattr(store.time, "sleep", lambda s: None)
    monkeypatch.setattr(store.shutil, "which", lambda n: "/usr/bin/false")
    with pytest.raises(RuntimeError):
        store.check()
    store.push_frames(tmp_path / "x.frames.h5")     # a failed upload of the copy is only a warning


def test_container_limits(tmp_path):
    (tmp_path / "cpu.max").write_text("1200000 100000\n")
    (tmp_path / "memory.max").write_text(str(62 * 1024 ** 3))
    assert timing.container_limits(tmp_path) == (12, 62.0)
    (tmp_path / "cpu.max").write_text("max 100000\n")
    (tmp_path / "memory.max").write_text("max\n")
    assert timing.container_limits(tmp_path) == (None, None)
