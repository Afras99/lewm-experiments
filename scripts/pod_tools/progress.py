"""Progress of training runs, read from their job.log (steps done and left, speed, hours left).

    python scripts/pod_tools/progress.py                    this pod's log
    python scripts/pod_tools/progress.py a/job.log b/job.log

The step total comes from the log, so 2x-steps controls are right too. Hours left are an estimate:
the speed printed last, plus MINUTES_PER_VALIDATION for each validation pass still to come.
"""
import re
import sys
from pathlib import Path

DEFAULT_LOG = "/workspace/lewm/job.log"
ERRORS = "Traceback|will retry"
MINUTES_PER_VALIDATION = 6.5    # seed 0 on an L4 took 5-9 min


def progress(text: str) -> str:
    runs = list(re.finditer(r'"run_id": "(\w+)"', text))
    if not runs:
        return f"no run has started in this log, errors {len(re.findall(ERRORS, text))}"
    run, text = runs[-1][1], text[runs[-1].end():]     # a pod can train several runs in one log
    total = int(re.search(r'"max_steps": (\d+)', text)[1])
    errors = len(re.findall(ERRORS, text))
    if "JOB DONE" in text:      # pod.sh prints it only when every run it was given has finished
        return f"{run}: finished ({total:,} steps), errors {errors}"
    steps = re.findall(r"Epoch (\d+)/-1\] step (\d+)/(\d+) \(([0-9.]+) it", text)
    if not steps:
        return f"{run}: no step printed yet, errors {errors}"
    epoch, step, per_epoch = map(int, steps[-1][:3])
    speed = float(steps[-1][3])
    done = epoch * per_epoch + step
    left = max(0, total - done)
    hours = f"{left / speed / 3600 + max(0, total // per_epoch - epoch) * MINUTES_PER_VALIDATION / 60:.1f}" if speed else None
    time_left = f"{speed} it/s, about {hours} h left" if hours else "time left is shown from the next epoch (just resumed)"
    return (f"{run}: step {done:,} of {total:,} ({100 * done / total:.1f}%), {left:,} left, "
            f"{time_left}, errors {errors}")


if __name__ == "__main__":
    for f in sys.argv[1:] or [DEFAULT_LOG]:
        print(progress(Path(f).read_text(errors="ignore")))
