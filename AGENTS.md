# AGENTS.md

Guide for coding agents (Claude Code, Codex, Cursor, ...) and people working in this repo. Read it before changing anything.

## Project

Research question (Vizuara RL-CV bootcamp, Problem 3, Option 2): **as LeWorldModel shrinks, where does planning on Push-T break, and which failure type appears first?** Full draft due 1 Feb 2027, then CoRL 2027.

Upstream: [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) pinned at `8edfeb336732b5f3ce7b8b210d0ba370a09e2cac` (in `configs/grid.yaml`), checked out by `scripts/setup.sh` into `third_party/le-wm` (not committed). Released checkpoint: `quentinll/lewm-pusht`. Package pins: `requirements.lock` (every package, exact), made from `requirements.txt`.

Every difference from upstream le-wm, with its reason, is listed in [DEVIATIONS.md](DEVIATIONS.md). Follow upstream wherever possible; add a row there for any new difference.

Everything measured goes on one page, [results/RESULTS.md](results/RESULTS.md); the append-only run log is [results/EXPERIMENTS.md](results/EXPERIMENTS.md). Keep this file for rules, DEVIATIONS.md for differences from upstream, RESULTS.md for numbers: do not repeat the same facts in other places.

## Fixed rules

- **Sizes** (`configs/model/`), latent fixed at 192 in all sizes:
  S4 18,034,478 (released) · S3 6,815,150 · S2 3,285,870 · S1 1,113,646. `python scripts/lewm.py count` must say OK for all four.
  S1's encoder needs `intermediate_size: 384` set explicitly (`vit_hf` otherwise keeps 768 and S1 becomes 1.34M).
- **Data**: 100% and 25% of training episodes. One split, drawn once **by episode** with `subset_seed` and saved in `configs/split/pusht_split.json` (`lewm.py split`): 10% of episodes are validation episodes, held out of every run, so both fractions (and every size and seed) validate on the same episodes; the 25% subset is 25% of the remaining training episodes and is shared by every size and seed. Never redraw it; training checks the file against the dataset.
- **Training length**: a fixed number of gradient steps, `train.max_steps` in `configs/grid.yaml` = 10 epochs on the 100% training clips; 25% runs get exactly the same number (≈ 40 epochs). Do not train to convergence or early-stop per run.
- **One GPU type per training seed, one code version**: all six runs of a seed (S1, S2, S3 at 100% and 25% data) train on one GPU type; the type may differ between seeds. GPU types differ slightly in rounding, so within a seed a mix could be mistaken for an effect of size or data. Finish each run on the GPU type it started on: resume does not check the GPU, so to restart a run on another type, first set the old run aside; do not delete it. Add the old GPU and the date to its folder name in the store, e.g. `runs/s1_d100_t1/` becomes `runs/s1_d100_t1_L4_2026-12-28/`, and do the same for its `trace/`, `checkpoints/` and `evals/` folders if they exist, and for its local folders on the same machine. The new run keeps the normal run id and starts from step 0; the code ignores the renamed folders. `hf` cannot rename a folder: copy it to the new name, check the copy, then remove the old name. The 2x-steps controls (`s1_d100_t0_x2`, `s2_d100_t0_x2`) use the same type as the 100% run of that size and seed. Every run uses one commit, `20b7a81` (seed 0's; keep the branch `runpod-setup`, which holds it), and `requirements.lock`. The GPU of each run is noted in `results/EXPERIMENTS.md`, because `train_info.json` is rewritten at every resume. The rule cannot cover S4: the team's S4 runs used an H100 and A100s.
- **Seeds**: train seeds 0, 1, 2; eval seeds 42, 43 with 150 episodes each (300 start states per model and planner).
- **Planners**: released CEM (300 samples, top 30, 30 iterations, horizon 5) and rate-matched CEM (one action per 5-step block, held; everything else identical).
- **Start states** are drawn exactly as upstream `eval.py` does, so every model sees the same starts for a given eval seed. Do not change the sampling code in `lewm_harness/evaluate.py`.
- **Official success**: at any step within 50, `||[pusher xy, block xy] - goal||` < 20 (one distance over the stacked 4-vector) **and** block angle error < 20°. Block-only success drops the pusher.
- **Statistics, fixed before any result (no peeking)**: per cell, mean over 3 train seeds with a 95% bootstrap interval resampling train seeds and start states together; comparisons with S4 are paired on start states. Planning **breaks** at the largest size more than 10 points below S4 at the same data fraction and planner, with the interval of the difference excluding zero. Do not add seeds, episodes, or change thresholds after looking at results.
- **Failure-type thresholds** (`lewm_harness/failures.py: RULES`) are **locked since 16 Dec 2026** (as at commit `91fdec0`): checked on the released checkpoint (seeds 42, 43, 44) against the seed-42 hand labels (results/RESULTS.md, section 4). They do not change.
- **Controls**: the S4 reference is our own trained S4 runs at the same data fraction, not the released checkpoint, which only checks that the harness reproduces known results; rate-matched CEM separates search from model; one S1 run with 2x steps checks undertraining; one S2 run with 2x steps (`s2_d100_t0_x2`, added after seed 0) checks whether S2's gap to S4 comes from step count, read as written in `results/EXPERIMENTS.md` before it started. The January controls (near-goal test; `s2_d100_t1_x2`, `s2_d100_t2_x2`, `s4_d100_t0_x2`, all on L4) are written, with their fixed readings, in `results/EXPERIMENTS.md` (2 Jan). 2x runs are outside the "breaks" rule; evaluate them by name (`eval --missing` skips them).
- **S4 runs trained elsewhere** count only if they are evaluated with this harness: put their `weights_final.pt` + `config.json` under `$STABLEWM_HOME/checkpoints/s4_d100_t0/` (etc.) and run `lewm.py eval`, so start states, planners and logging are identical.
- **First real-data check**: `notebooks/02_verify.ipynb` (counts, released ckpt ≈ 134/127/129 on seeds 42/43/44 (results/RESULTS.md), rate-matched CEM, hand-label check, disconnect/resume, timing).

## Names

- Run: `s1_d025_t0` = size S1, 25% data, train seed 0. Training-length controls: `s1_d100_t0_x2`, `s2_d100_t0_x2` (twice the steps, `--steps-mult 2`). Timing and test runs: `<run>__timing`, `<run>__<tag>`; short or test evals: `<eval_id>__n3` (auto when `--episodes` is below the plan) or `<eval_id>__<tag>`. None of them count: `tables` skips them.
- Eval: `s1_d025_t0__cem_rate_matched__e42`. `released` = the released checkpoint.
- Episode n of an eval = `env_{n-1}.mp4` in videos (1-based episodes everywhere).

## How to run

Colab: `notebooks/01_runner.ipynb` (setup cell, one `TASK` line, save cell).

RunPod: `scripts/pod.sh`, one command from an empty pod to a running job (details at the top of the file):

```
git clone https://github.com/Afras99/lewm-experiments /workspace/lewm-experiments && cd /workspace/lewm-experiments
git checkout 20b7a81                            # the run commit (see "one code version" above)
bash scripts/pod.sh time <label>                # 300-step timing, no real training
bash scripts/pod.sh train s1_d100_t0 [more]     # these runs, one after the other, in the background
bash scripts/pod.sh log                         # follow it
```

Pod: about 150 GB volume disk at `/workspace`, CUDA 13.0 or newer, `HF_TOKEN` as a RunPod secret and
`LEWM_STORE=<hf user>/<private bucket>` as a variable. Parallel training = several pods with different run ids.
The store (`lewm_harness/store.py`) holds the fast dataset copy, one resume checkpoint per unfinished run (copied
every 10 min), final weights and logs, so a pod can be deleted at any time and a new one continues the run. A run
that another live pod is training is refused. On Colab or a laptop, `lewm.py collect` brings weights, logs and
timings back.

The pod keeps the run commit checked out, so take newer helpers from main without switching:
`git fetch origin main && git show origin/main:scripts/pod_tools/progress.py > /workspace/progress.py` (steps done and left,
also for 2x runs). `scripts/pod_tools/recheck.py <run_id> ...`, run from a checkout of main, rechecks finished runs from the store.

Anywhere else:

```
LEWM_ROOT=... STABLEWM_HOME=$LEWM_ROOT/swm LOCAL_DATASET_DIR=... bash scripts/setup.sh
python scripts/lewm.py fetch | count | status
python scripts/lewm.py rechunk                       # once per machine: fast identical copy of the dataset
python scripts/lewm.py split                         # once; commit configs/split/ and grid.yaml max_steps
python scripts/lewm.py time --label free1            # 300 steps of S1-S3 at 100%/25% -> results/timing/
python scripts/lewm.py train s1_d100_t0 [--max-steps 300]
python scripts/lewm.py train --next --sizes s1 s2
python scripts/lewm.py eval released | eval <run_id> | eval --missing
python scripts/lewm.py tables
python scripts/lewm.py near-goal s2_d100_t0 s4_d100_t0 ...   # near-goal test on finished weights, CPU is enough
python scripts/lewm.py collect                       # from the shared store: weights, logs, timings
python scripts/lewm.py note "..."
python -m pytest -q tests        # CPU only, no data needed
```

## Where things go

- In git: code, configs (incl. `configs/split/pusht_split.json`), `results/eval/<eval_id>/{episodes.csv,summary.json}`, `results/timing/`, `results/tables/`, `results/near_goal/`, `results/RESULTS.md`, `results/EXPERIMENTS.md`.
- Outside git under `$LEWM_ROOT` (Drive / RunPod volume): `swm/checkpoints/<run_id>/weights_final.pt`, `runs/<run_id>/` (resume files `lightning/last.ckpt` every 500 steps and `lightning/epoch_end.ckpt` every epoch, latest only, both deleted when the run finishes; configs), `eval/<eval_id>/states.npz`. Keep Drive use under ~1 GB: no per-epoch weights, no videos unless needed.
- Shared store, a private Hugging Face bucket (`LEWM_STORE`): the same run folders and weights for pods, plus the fast dataset copy (37 GB; free private storage is 100 GB). Also `evals/<run_id>/` (evaluations with `states.npz`) and `trace/<run_id>/` (epoch-end checkpoints, logs, code, package list). These are the only copies: do not delete them.
- The dataset (13 GB download, 46 GB unpacked) is used from local disk (`LOCAL_DATASET_DIR`), never in git. `lewm.py fetch` takes it from a copy on Drive (`DRIVE_DATASET_DIR`, the owner's choice; outside the 1 GB study budget) if present, else the official Hugging Face download.

## Do

- Change behaviour through `configs/` first; keep `lewm_harness/` thin over upstream code.
- Run `pytest` and `lewm.py count` after any change to models, planners, failures or statistics.
- Log every training session, evaluation and decision in `results/EXPERIMENTS.md` (the CLI does this automatically; use `note` for decisions).
- Keep `notebooks/LeWorldModel_PushT_Colab.ipynb` as it is: it is the reported baseline.

## Don't

- Don't edit upstream code in `third_party/`, or bump the pinned commit or package versions mid-study.
- Don't commit checkpoints, datasets, `.npz` states, videos, tokens or `.env` files.
- Don't rewrite or delete old lines in `results/EXPERIMENTS.md`; add a new line that corrects them.
- Don't overwrite or delete an existing `results/eval/<eval_id>/`; rerun under a clearly noted new id if needed.
- Don't report a single seed as a result, or compare models on different start states.
- Don't change success rules, failure thresholds or the "breaks" rule after seeing new-model results.
