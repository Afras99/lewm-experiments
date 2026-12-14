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
  python scripts/lewm.py check-rules                   # failure types vs the seed-42 hand labels
  python scripts/lewm.py train s1_d100_t0 --steps-mult 2   # training-length control (s1_d100_t0_x2)
  python scripts/lewm.py note "S1 timing: 300 steps took 4 min on L4"
"""
import argparse
import json
import os
import sys
from pathlib import Path

# Colab exports MPLBACKEND=module://matplotlib_inline.backend_inline, which the study venv does not
# have; matplotlib then fails on import (via torchmetrics). Nothing here draws, so use Agg.
if os.environ.get("MPLBACKEND", "").startswith("module://"):
    os.environ["MPLBACKEND"] = "Agg"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lewm_harness.log import log  # noqa: E402
from lewm_harness.runs import Eval, Run, all_evals, all_runs, eval_tag, grid  # noqa: E402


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
        if not a.run:
            sys.exit("Give a run id, or use --next.")
        run = Run.parse(a.run)
        if run.is_test:
            sys.exit(f"{a.run}: give the base run id and use --tag / --max-steps for test runs.")
    if a.steps_mult != 1:
        run = Run(run.size, run.fraction, run.seed, a.steps_mult)
    print(f"Training {run.id}", flush=True)
    run_dir = train(run, overrides=a.override, max_steps_override=a.max_steps, tag=a.tag)
    done = json.loads((run_dir / "train_done.json").read_text())
    extra = (f", {done['sec_per_step']:.3f} s/step, full run ~{done['projected_full_run_hours']} h on {done['gpu']}"
             if done.get("sec_per_step") else "")
    log("timing" if a.max_steps else "train", done["run_id"],
        f"step {done['global_step']}/{done['max_steps']}, {done['seconds_this_session']}s this session{extra}"
        + (f", resumed from step {done['resumed_from_step']}" if done.get("resumed_from_step") is not None else "")
        + (" (finished)" if done["finished"] else " (stopped, resume later)"), str(run_dir))


def cmd_eval(a):
    from lewm_harness.evaluate import evaluate
    g = grid()
    if a.missing:
        todo = [e for e in all_evals() if not eval_done(e) and
                (e.run_id == "released" or (Run.parse(e.run_id).size in a.sizes and run_finished(Run.parse(e.run_id))))]
    else:
        if not a.run:
            sys.exit("Give a run id (or 'released'), or use --missing.")
        if a.run != "released":
            Run.parse(a.run)  # fail early on a typo
        planners = [a.planner] if a.planner else g["planners"]
        seeds = [a.eval_seed] if a.eval_seed is not None else g["eval_seeds"]
        tag = eval_tag(a.episodes, a.tag, g["episodes_per_eval_seed"])
        if tag:
            print(f"Test evaluation (tag '{tag}'): saved separately, never counted in tables", flush=True)
        todo = [Eval(a.run, p, s, tag) for p in planners for s in seeds]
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


def cmd_check_rules(a):
    import pandas as pd
    from lewm_harness.failures import compare_with_hand_labels
    from lewm_harness.runs import REPO
    ev = Eval("released", "cem", 42)
    if not (ev.repo_dir / "episodes.csv").exists():
        print("Run `lewm.py eval released --planner cem --eval-seed 42` first.")
        return
    m = compare_with_hand_labels(pd.read_csv(ev.repo_dir / "episodes.csv"),
                                 pd.read_csv(REPO / "results" / "hand_labels_seed42.csv"))
    pd.set_option("display.width", 200)
    print(m.drop(columns=["note"]).round(1).to_string(index=False))
    print(f"\nAgreement with hand labels: {int(m['agrees'].sum())}/{len(m)}")
    print("State-based types of all seed-42 failures:",
          pd.read_csv(ev.repo_dir / "episodes.csv").query("~success_evaluator")["failure_type"].value_counts().to_dict())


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
    t.add_argument("--max-steps", type=int, help="timing/test runs only, e.g. 300 (saved as <run>__timing)")
    t.add_argument("--tag", help="name for a test run folder, e.g. resumetest -> <run>__resumetest")
    t.add_argument("--steps-mult", type=int, default=1, help="training-length control, 2 -> <run>_x2")
    t.add_argument("--override", nargs="*", default=[], help="extra Hydra overrides for le-wm's train config")
    t.set_defaults(f=cmd_train)
    e = sub.add_parser("eval")
    e.add_argument("run", nargs="?")
    e.add_argument("--planner")
    e.add_argument("--eval-seed", type=int)
    e.add_argument("--missing", action="store_true")
    e.add_argument("--sizes", nargs="+", default=["s1", "s2", "s3", "s4"])
    e.add_argument("--episodes", type=int, help="default from configs/grid.yaml (150); fewer -> test eval tagged n<episodes>")
    e.add_argument("--tag", help="name for a test evaluation, e.g. smoke -> <eval_id>__smoke (never counted)")
    e.add_argument("--video", action="store_true")
    e.add_argument("--device", default="cuda")
    e.set_defaults(f=cmd_eval)
    sub.add_parser("tables").set_defaults(f=cmd_tables)
    sub.add_parser("check-rules", help="compare state-based failure types with the seed-42 hand labels").set_defaults(f=cmd_check_rules)
    n = sub.add_parser("note")
    n.add_argument("text")
    n.add_argument("--id")
    n.set_defaults(f=cmd_note)
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
