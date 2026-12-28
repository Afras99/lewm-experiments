# lewm-experiments

How small can LeWorldModel be before planning on Push-T breaks, and which failure type appears first?
(Vizuara RL-CV bootcamp, Problem 3, Option 2.)

Upstream: [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) pinned at `8edfeb3`, checked out into
`third_party/` by `scripts/setup.sh`. The harness imports upstream's model, loss, data pipeline and
evaluator and changes only what the plan needs.

**Read these three:**

- [results/RESULTS.md](results/RESULTS.md): everything measured so far, on one page.
- [AGENTS.md](AGENTS.md): the fixed plan (sizes, data, steps, seeds, planners, success, statistics), names, and how to run.
- [DEVIATIONS.md](DEVIATIONS.md): every difference from upstream le-wm, and why.

## Layout

```
configs/
  grid.yaml                 the whole experiment: sizes, fractions, seeds, planners, training settings
  split/pusht_split.json    validation episodes and the 25% subset (drawn once, seed 2026)
  model/lewm_s{1..4}.yaml   the four sizes (latent 192)
  planner/                  released CEM and rate-matched CEM
lewm_harness/               runs, sizes, data split, training, planners, evaluation, failures, results,
                            timing, fast data reads (fastio, rechunk), dataset download (assets), shared store, log
scripts/lewm.py             the one entry point (fetch, rechunk, count, split, time, train, eval, tables, status, note)
scripts/setup.sh            pin le-wm, build the venv from requirements.lock
scripts/pod.sh              RunPod: one command from an empty pod to a timing or training job
scripts/pod_tools/          progress of a running job; recheck of finished runs from the shared store
notebooks/01_runner.ipynb   Colab: Setup cell, one TASK line, Save cell
notebooks/02_verify.ipynb   one-off checks on real data
notebooks/LeWorldModel_PushT_Colab.ipynb   the original released-checkpoint baseline (unchanged)
results/                    RESULTS.md, EXPERIMENTS.md (log), eval/, timing/, review_dec16/, tables/
tests/                      CPU tests (python -m pytest -q tests)
```

Checkpoints and per-step states live outside git under `$LEWM_ROOT` (Drive on Colab) and, for RunPod
runs, in a private Hugging Face bucket; the dataset
lives on the runtime's local disk. See AGENTS.md, "Where things go".
