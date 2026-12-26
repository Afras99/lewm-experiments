"""Timing of training steps and projections for the full grid.

`lewm.py time` trains each requested (size, fraction) for a few hundred steps (saved as
<run>__timing, never counted) and writes one JSON per machine session to results/timing/,
plus a row per run in results/timing/timing.csv. Each row has:

  * the machine: GPU, CPU count, RAM, Colab tier/account label
  * seconds per optimizer step after a warm-up, split into data wait and compute
  * projected hours for one full run and for the grid this person trains, and Colab compute
    units at the published per-hour rates
"""
from __future__ import annotations

import csv
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

from .runs import REPO

TIMING_DIR = REPO / "results" / "timing"
WARMUP_STEPS = 20

# Colab compute units per hour (user measurements, Dec 2026; Google does not publish a table).
# Sources: fastero.com/blog/google-colab-gpu, mccormickml.com (Colab GPUs features & pricing).
COLAB_UNITS_PER_HOUR = {"T4": 1.19, "L4": 1.71, "A100": 5.40, "A100-80GB": 7.52, "H100": 18.0}


def container_limits(root: Path = Path("/sys/fs/cgroup")) -> tuple[int | None, float | None]:
    """(CPUs, RAM in GB) this container may use. A RunPod pod sees the whole host's CPUs and RAM."""
    cpus = ram = None
    try:
        quota, period = (root / "cpu.max").read_text().split()
        cpus = None if quota == "max" else max(1, round(int(quota) / int(period)))
    except (OSError, ValueError):
        pass
    try:
        ram = round(int((root / "memory.max").read_text()) / 1024 ** 3, 1)
    except (OSError, ValueError):   # "max" = no limit
        pass
    return cpus, ram


def machine_info() -> dict:
    import torch
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    ram_gb = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                ram_gb = round(int(line.split()[1]) / 1024 ** 2, 1)
    except OSError:
        pass
    max_cpus, max_ram = container_limits()
    cpus = min(cpus, max_cpus or cpus)
    ram_gb = min(ram_gb or max_ram, max_ram) if max_ram else ram_gb
    gpu, vram_gb, cap = "cpu", None, None
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        gpu, vram_gb, cap = p.name, round(p.total_memory / 1024 ** 3, 1), f"{p.major}.{p.minor}"
    disk_gb = None
    try:
        import shutil
        disk_gb = round(shutil.disk_usage(os.environ.get("LOCAL_DATASET_DIR") or "/").total / 1e9)
    except OSError:
        pass
    return {"gpu": gpu, "gpu_vram_gb": vram_gb, "gpu_compute_capability": cap, "cpus": cpus,
            "ram_gb": ram_gb, "local_disk_gb": disk_gb, "torch": torch.__version__,
            "python": platform.python_version(), "colab": "COLAB_RELEASE_TAG" in os.environ}


def gpu_key(gpu_name: str) -> str | None:
    n = gpu_name.upper()
    if "A100" in n:
        return "A100-80GB" if "80" in n else "A100"
    for k in ("H100", "L4", "T4"):
        if k in n:
            return k
    return None


def make_step_timer(Callback, torch):
    """Lightning callback: per-step wall time split into data wait and compute, after a warm-up.

    data wait = end of the previous step -> start of this step (the loader producing the batch)
    compute   = start -> end of this step, with a CUDA sync so queued GPU work is counted
    """
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)

    class StepTimer(Callback):
        def __init__(self):
            self.prev_end = None
            self.batch_start = None
            self.data = []
            self.compute = []
            self.t0 = self.s0 = None
            self.sec_per_step = None

        def on_train_batch_start(self, trainer, *args):
            now = time.perf_counter()
            if self.prev_end is not None and trainer.global_step >= WARMUP_STEPS:
                self.data.append(now - self.prev_end)
            self.batch_start = now

        def on_train_batch_end(self, trainer, *args):
            sync()
            now = time.perf_counter()
            s = trainer.global_step
            if s > WARMUP_STEPS and self.batch_start is not None:
                self.compute.append(now - self.batch_start)
            self.prev_end = now
            if self.t0 is None and s >= WARMUP_STEPS:
                self.t0, self.s0 = time.time(), s
            elif self.t0 is not None and s > self.s0:
                self.sec_per_step = (time.time() - self.t0) / (s - self.s0)

        def on_validation_start(self, trainer, *args):
            self.prev_end = None   # a validation pass is not data wait

        def summary(self) -> dict:
            n = min(len(self.data), len(self.compute))
            if not n:
                return {"sec_per_step": self.sec_per_step, "timed_steps": 0}
            d, c = sum(self.data[-n:]) / n, sum(self.compute[-n:]) / n
            return {"sec_per_step": self.sec_per_step, "timed_steps": n,
                    "data_wait_sec_per_step": round(d, 4), "compute_sec_per_step": round(c, 4),
                    "data_wait_share": round(d / (d + c), 3)}

    return StepTimer()


def grid_runs_for(sizes, fractions, seeds, x2_control: bool) -> dict:
    """Number of full-length run equivalents per size (S1 x2 control counts as 2)."""
    out = {s: len(fractions) * len(seeds) for s in sizes}
    if x2_control and "s1" in out:
        out["s1"] += 2
    return out


def project(rows: list[dict], max_steps: int, sizes, fractions, seeds, x2_control=True) -> dict:
    """Hours for one full run per (size, fraction) and for the whole grid of these sizes.

    Each (size, fraction) is costed at its own measured s/step when the rows carry a fraction
    (falling back to the size's mean). The S1 2x-steps control is one 100%-data run at twice the
    steps, so it is costed as 2 x the S1 100% s/step (not 2 average runs, which undercounted it)."""
    by_size, by_cell = {}, {}
    for r in rows:
        if r.get("sec_per_step"):
            by_size.setdefault(r["size"], []).append(r["sec_per_step"])
            if r.get("fraction") is not None:
                by_cell.setdefault((r["size"], int(r["fraction"])), []).append(r["sec_per_step"])
    per_size_sps = {s: sum(v) / len(v) for s, v in by_size.items()}

    def sps(size, fraction):
        v = by_cell.get((size, int(fraction)))
        return sum(v) / len(v) if v else per_size_sps[size]

    present = [s for s in sizes if s in per_size_sps]
    n_runs = grid_runs_for(present, fractions, seeds, x2_control)
    hours = {}
    for s in present:
        sec = sum(sps(s, f) for f in fractions) * len(seeds) * max_steps
        if x2_control and s == "s1":
            sec += 2 * sps(s, 100) * max_steps
        hours[s] = round(sec / 3600, 1)
    gpu = rows[0]["gpu"] if rows else "cpu"
    rate = COLAB_UNITS_PER_HOUR.get(gpu_key(gpu) or "", None)
    total = round(sum(hours.values()), 1)
    return {"max_steps": max_steps, "runs_per_size": n_runs,
            "hours_per_full_run": {s: round(v * max_steps / 3600, 1) for s, v in per_size_sps.items()},
            "grid_hours_by_size": hours, "grid_hours_total": total,
            "colab_units_per_hour": rate,
            "colab_units_total": round(total * rate) if rate else None,
            "note": "training only; evaluation and dataset download/setup not included"}


def write(machine: dict, rows: list[dict], projection: dict, label: str) -> Path:
    TIMING_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M")
    gk = (gpu_key(machine["gpu"]) or machine["gpu"]).replace(" ", "_")
    name = f"{stamp}__{gk}" + (f"__{label}" if label else "")
    out = TIMING_DIR / f"{name}.json"
    out.write_text(json.dumps({"when_utc": stamp, "label": label, "machine": machine,
                               "runs": rows, "projection": projection}, indent=2) + "\n")
    append_csv(json.loads(out.read_text()))
    return out


def append_csv(session: dict) -> None:
    """One row per run of a timing session (the contents of its JSON) in timing.csv."""
    cols = ["when_utc", "label", "gpu", "cpus", "ram_gb", "run_id", "size", "fraction", "steps",
            "sec_per_step", "data_wait_sec_per_step", "compute_sec_per_step", "data_wait_share",
            "setup_seconds", "precision", "num_workers", "projected_full_run_hours"]
    csv_path = TIMING_DIR / "timing.csv"
    new = not csv_path.exists()
    with csv_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in session["runs"]:
            w.writerow({**r, "when_utc": session["when_utc"], "label": session["label"],
                        "cpus": session["machine"]["cpus"], "ram_gb": session["machine"]["ram_gb"]})


def report(machine: dict, rows: list[dict], projection: dict) -> str:
    lines = [f"GPU {machine['gpu']} ({machine['gpu_vram_gb']} GB), {machine['cpus']} CPUs, "
             f"{machine['ram_gb']} GB RAM, disk {machine['local_disk_gb']} GB",
             f"{'run':22} {'s/step':>7} {'data':>7} {'compute':>8} {'data%':>6} {'full run h':>10}"]
    for r in rows:
        f = lambda k, fmt: (format(r[k], fmt) if r.get(k) is not None else "-")
        share = f"{r['data_wait_share'] * 100:.0f}%" if r.get("data_wait_share") is not None else "-"
        lines.append(f"{r['run_id']:22} {f('sec_per_step', '.3f'):>7} {f('data_wait_sec_per_step', '.3f'):>7} "
                     f"{f('compute_sec_per_step', '.3f'):>8} {share:>6} {f('projected_full_run_hours', '.1f'):>10}")
    p = projection
    lines.append(f"Full run = {p['max_steps']:,} steps. Grid ({p['runs_per_size']} run-equivalents): "
                 + ", ".join(f"{s.upper()} {h} h" for s, h in p["grid_hours_by_size"].items())
                 + f" = {p['grid_hours_total']} h"
                 + (f" = ~{p['colab_units_total']} Colab units at {p['colab_units_per_hour']}/h"
                    if p["colab_units_total"] else ""))
    return "\n".join(lines)
