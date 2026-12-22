"""Private Hugging Face bucket shared by every pod and by Colab (env LEWM_STORE = <hf user>/<bucket>).

Pods keep nothing: checkpoints, final weights and logs are copied here while a run trains, so a
deleted pod can be replaced by a new one that resumes the run, and Colab evaluates the weights.
Buckets are overwritten in place (no history), so one checkpoint per unfinished run is kept.

    data/                    pusht_expert_train.frames.h5, the fast copy made by `rechunk`
    runs/<run_id>/           lightning/*.ckpt, train_info.json, train_config.yaml, train_done.json, claim.json
    checkpoints/<run_id>/    weights_final.pt + config.json, once the run is finished
    logs/<machine>/          that machine's log lines and timing JSONs

Uses the `hf` command line tool (its own environment, see scripts/setup.sh: the study's pinned
huggingface_hub is older than buckets) and the HF_TOKEN environment variable. Nothing here
changes training: the copying runs in a separate process.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .runs import REPO, Run, lewm_root

EVERY_SECONDS = 600
CLAIM_MINUTES = 45      # a claim not refreshed for this long belongs to a dead pod


def bucket() -> str | None:
    return os.environ.get("LEWM_STORE") or None


def machine() -> str:
    return os.environ.get("RUNPOD_POD_ID") or socket.gethostname()


def _hf(*args, check: bool = True, tries: int = 3) -> bool:
    exe = shutil.which("hf") or str(Path.home() / ".local/bin/hf")
    for i in range(tries if check else 1):
        p = subprocess.run([exe, *map(str, args)], capture_output=True, text=True)
        if p.returncode == 0:
            return True
        if i + 1 < tries and check:
            time.sleep(5 * (i + 1))
    if check:
        raise RuntimeError(f"hf {' '.join(map(str, args))} failed:\n{(p.stderr or p.stdout)[-1500:]}")
    return False


def _uri(*parts) -> str:
    return "/".join([f"hf://buckets/{bucket()}", *map(str, parts)])


def _swm_checkpoints() -> Path:
    return Path(os.environ["STABLEWM_HOME"]) / "checkpoints"


def _finished(run_dir: Path) -> bool:
    f = run_dir / "train_done.json"
    return f.exists() and json.loads(f.read_text()).get("finished", False)


# ---- claims: two pods never train the same run
def _write_claim(rid: str, released: bool = False) -> None:
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "claim.json"
        f.write_text(json.dumps({"machine": machine(), "time": time.time(), "released": released}))
        _hf("buckets", "cp", f, _uri("runs", rid, "claim.json"))


def _read_claim(rid: str) -> dict | None:
    with tempfile.TemporaryDirectory() as d:
        _hf("sync", _uri("runs", rid), d, "--include", "claim.json")   # empty when there is none
        f = Path(d) / "claim.json"
        return json.loads(f.read_text()) if f.exists() else None


def claim(rid: str, settle_seconds: float = 5) -> None:
    """Take the run for this machine, or exit if another machine is training it."""
    def other(c):
        return (c and c["machine"] != machine() and not c.get("released")
                and time.time() - c["time"] < CLAIM_MINUTES * 60)
    c = _read_claim(rid)
    if not other(c):
        _write_claim(rid)
        time.sleep(settle_seconds)      # two pods starting together: the last write wins
        c = _read_claim(rid)
    if other(c):
        raise SystemExit(f"{rid} is being trained on {c['machine']} (seen {(time.time() - c['time']) / 60:.0f} min "
                         f"ago). Pick another run, or wait {CLAIM_MINUTES} min after that machine is gone.")


# ---- copy a run up and down
def pull_run(run: Run) -> None:
    """Bring a run's checkpoint (or its finished weights) here, unless this machine already has it."""
    if any((run.dir / "lightning" / c).exists() for c in ("last.ckpt", "epoch_end.ckpt")) or _finished(run.dir):
        return
    run.dir.mkdir(parents=True, exist_ok=True)
    _hf("sync", _uri("runs", run.id), run.dir, "--exclude", "claim.json")
    if _finished(run.dir):
        _hf("sync", _uri("checkpoints", run.id), _swm_checkpoints() / run.id)


def push_run(run: Run, stopped: bool = False) -> None:
    done = _finished(run.dir)
    if done:    # weights first: a run only counts as finished in the store once they are there
        weights = _swm_checkpoints() / run.id
        if not (weights / "weights_final.pt").exists():
            raise RuntimeError(f"{run.id} is finished but {weights}/weights_final.pt is missing")
        _hf("sync", weights, _uri("checkpoints", run.id))
    _hf("sync", run.dir, _uri("runs", run.id), "--exclude", "claim.json",
        *(["--delete"] if done else []))    # finished: drop the resume checkpoints there too
    _write_claim(run.id, released=done or stopped)


def push_logs() -> None:
    log = Path(os.environ.get("LEWM_LOG", REPO / "results" / "EXPERIMENTS.md"))
    with tempfile.TemporaryDirectory() as d:
        if log.exists() and log.resolve() != (REPO / "results" / "EXPERIMENTS.md").resolve():
            shutil.copy(log, Path(d) / "log.md")
        label = os.environ.get("LEWM_LABEL")
        if label:
            for f in (REPO / "results" / "timing").glob(f"*__{label}.json"):
                shutil.copy(f, d)
        if any(Path(d).iterdir()):
            _hf("sync", d, _uri("logs", machine()))


def watch(run: Run, every: float, parent: int) -> None:
    """Copy the run up every `every` seconds until the training process is gone."""
    last = time.time()
    while os.getppid() == parent:
        time.sleep(1)
        if time.time() - last >= every:
            try:
                push_run(run)
            except Exception as e:      # a network problem must not disturb training
                print(f"store: {e} (will retry)", file=sys.stderr, flush=True)
            last = time.time()


class session:
    """`with session(run):` around training: claim, resume from the store, copy up while it trains."""
    def __init__(self, run: Run):
        self.run, self.p = run, None

    def __enter__(self):
        if not bucket():
            print("NOTE: LEWM_STORE is not set, so this run exists only on this machine.", flush=True)
            return self
        claim(self.run.id)
        pull_run(self.run)
        self.p = subprocess.Popen([sys.executable, "-m", "lewm_harness.store", self.run.id,
                                   str(EVERY_SECONDS), str(os.getpid())], cwd=REPO)
        return self

    def __exit__(self, *exc):
        if self.p:
            self.p.terminate()
            self.p.wait()
            push_run(self.run, stopped=True)


# ---- the other side: collect everything (Colab, laptop)
def collect() -> None:
    """Weights of finished runs into $STABLEWM_HOME, their records into $LEWM_ROOT/runs, and the
    machines' log lines and timing files into results/ (ready to commit)."""
    from . import timing
    from .log import merge_lines
    _hf("sync", _uri("checkpoints"), _swm_checkpoints())
    _hf("sync", _uri("runs"), lewm_root() / "runs", "--include", "*.json", "--include", "*.yaml",
        "--exclude", "*claim.json")
    with tempfile.TemporaryDirectory() as d:
        _hf("sync", _uri("logs"), d)
        n = merge_lines(sorted(Path(d).glob("*/log.md")))
        new = [f for f in sorted(Path(d).glob("*/*.json")) if not (timing.TIMING_DIR / f.name).exists()]
        for f in new:
            shutil.copy(f, timing.TIMING_DIR)
            timing.append_csv(json.loads(f.read_text()))
    print(f"Collected: {n} new log lines, {len(new)} new timing files.")


# ---- the fast dataset copy, so the next pod downloads it instead of making it
def pull_frames(dst: Path) -> bool:
    dst = Path(dst)
    if not bucket() or dst.exists():
        return dst.exists()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".download")
    if not _hf("buckets", "cp", _uri("data", dst.name), tmp, check=False):
        tmp.unlink(missing_ok=True)
        return False
    os.replace(tmp, dst)
    return True


def push_frames(src: Path) -> None:
    if bucket():
        try:
            _hf("buckets", "cp", src, _uri("data", Path(src).name))
        except RuntimeError as e:   # only costs the next pod the ten minutes to make it again
            print(f"WARNING: the fast dataset copy was not saved to the store: {e}", flush=True)


def check() -> None:
    """Write to the store and read it back, so a bad token or name stops a pod in its first minutes."""
    stamp = str(time.time())
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "check.txt"
        f.write_text(stamp)
        _hf("buckets", "cp", f, _uri("logs", machine(), "check.txt"))
        f.unlink()
        _hf("buckets", "cp", _uri("logs", machine(), "check.txt"), f)
        if f.read_text() != stamp:
            raise RuntimeError(f"{bucket()}: read back something else than was written")
    print(f"Store {bucket()}: write and read OK", flush=True)


if __name__ == "__main__":
    watch(Run.parse(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]))
