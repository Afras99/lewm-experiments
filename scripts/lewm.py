#!/usr/bin/env python
"""One entry point for the size study.

  python scripts/lewm.py fetch                         # dataset + released checkpoint
  python scripts/lewm.py count                         # S1-S4 parameter counts vs expected
  python scripts/lewm.py status                        # which runs are trained / evaluated
  python scripts/lewm.py train s1_d025_t0              # train (or resume) one run
  python scripts/lewm.py train --next --sizes s1 s2    # train the first unfinished S1/S2 run
  python scripts/lewm.py eval released --planner cem --eval-seed 42
  python scripts/lewm.py eval --missing --sizes s1 s2  # every missing eval for finished S1/S2 runs
  python scripts/lewm.py tables                        # results/tables/cells.{csv,md}
  python scripts/lewm.py note "S1 timing: 300 steps took 4 min on L4"
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lewm_harness.log import log  # noqa: E402
from lewm_harness.runs import Eval, Run, all_evals, all_runs, grid  # noqa: E402


def run_finished(r: Run) -> bool:
    f = r.dir / "train_done.json"
    return f.exists() and json.loads(f.read_text()).get("finished", False)


def eval_done(e: Eval) -> bool:
    return (e.repo_dir / "summary.json").exists()


def cmd_count(a):
    from lewm_harness.sizes import EXPECTED, counts
    for size, c in counts().items():
        ok = "OK" if c["total"] == EXPECTED[size] else f"MISMATCH (expected {EXPECTED[size]:,})"
        print(f"{size.upper()}: {c['total']:>11,}  {ok}   " +
              "  ".join(f"{k}={v:,}" for k, v in c.items() if k != "total"))


def cmd_status(a):
    g = grid()
    print(f"{'run':14} {'trained':8} " + " ".join(f"{p[:12]:>12}" for p in g["planners"]))
    for rid in [g["released"]["run_id"]] + [r.id for r in all_runs()]:
        trained = "release" if rid == "released" else ("yes" if run_finished(Run.parse(rid)) else
                                                       ("partial" if (Run.parse(rid).dir / "lightning" / "last.ckpt").exists() else "-"))
        cells = []
        for p in g["planners"]:
            n = sum(eval_done(Eval(rid, p, s)) for s in g["eval_seeds"])
            cells.append(f"{n}/{len(g['eval_seeds'])}")
        print(f"{rid:14} {trained:8} " + " ".join(f"{c:>12}" for c in cells))


def cmd_train(a):
    from lewm_harness.train import train
    if a.next:
        todo = [r for r in all_runs() if r.size in a.sizes and not run_finished(r)]
        if not todo:
            print("Every run for these sizes is finished.")
            return
        run = todo[0]
    else:
        run = Run.parse(a.run)
    print(f"Training {run.id}", flush=True)
    run_dir = train(run, overrides=a.override, max_steps_override=a.max_steps)
    done = json.loads((run_dir / "train_done.json").read_text())
    log("timing" if a.max_steps else "train", done["run_id"], f"step {done['global_step']}/{done['max_steps']}, {done['seconds_this_session']}s this session"
        + (" (finished)" if done["finished"] else " (stopped, resume later)"), str(run_dir))


def cmd_eval(a):
    from lewm_harness.evaluate import evaluate
    g = grid()
    if a.missing:
        todo = [e for e in all_evals() if not eval_done(e) and
                (e.run_id == "released" or (Run.parse(e.run_id).size in a.sizes and run_finished(Run.parse(e.run_id))))]
    else:
        planners = [a.planner] if a.planner else g["planners"]
        seeds = [a.eval_seed] if a.eval_seed else g["eval_seeds"]
        todo = [Eval(a.run, p, s) for p in planners for s in seeds]
    for e in todo:
        ckpt = g["released"]["checkpoint"] if e.run_id == "released" else Run.parse(e.run_id).checkpoint
        print(f"Evaluating {e.id} ({ckpt})", flush=True)
        s = evaluate(e, ckpt, num_eval=a.episodes, video=a.video, device=a.device)
        log("eval", e.id, f"success {s['success_rate']:.1f}%, block-only {s['block_only_success_rate']:.1f}%, "
            f"{s['episodes']} eps, {s['seconds']}s", str(e.dir))


def cmd_fetch(a):
    import os
    from lewm_harness.assets import fetch_dataset, fetch_released_checkpoint
    fetch_dataset(Path(os.environ.get("LOCAL_DATASET_DIR") or os.environ["STABLEWM_HOME"]))
    print("Released checkpoint at", fetch_released_checkpoint())


def cmd_tables(a):
    from lewm_harness.results import write_tables
    write_tables()


def cmd_note(a):
    log("note", a.id or "-", a.text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("count").set_defaults(f=cmd_count)
    sub.add_parser("status").set_defaults(f=cmd_status)
    sub.add_parser("fetch", help="download the Push-T dataset and the released checkpoint").set_defaults(f=cmd_fetch)
    t = sub.add_parser("train")
    t.add_argument("run", nargs="?")
    t.add_argument("--next", action="store_true")
    t.add_argument("--sizes", nargs="+", default=["s1", "s2"])
    t.add_argument("--max-steps", type=int, help="timing runs only, e.g. 300")
    t.add_argument("--override", nargs="*", default=[], help="extra Hydra overrides for le-wm's train config")
    t.set_defaults(f=cmd_train)
    e = sub.add_parser("eval")
    e.add_argument("run", nargs="?")
    e.add_argument("--planner")
    e.add_argument("--eval-seed", type=int)
    e.add_argument("--missing", action="store_true")
    e.add_argument("--sizes", nargs="+", default=["s1", "s2", "s3", "s4"])
    e.add_argument("--episodes", type=int, help="default from configs/grid.yaml (150)")
    e.add_argument("--video", action="store_true")
    e.add_argument("--device", default="cuda")
    e.set_defaults(f=cmd_eval)
    sub.add_parser("tables").set_defaults(f=cmd_tables)
    n = sub.add_parser("note")
    n.add_argument("text")
    n.add_argument("--id")
    n.set_defaults(f=cmd_note)
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
