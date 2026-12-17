# Results: how small can LeWorldModel get before planning on Push-T breaks?

The one page for everything measured so far. Raw files are linked from each section; the
append-only log of every run is [EXPERIMENTS.md](EXPERIMENTS.md). The agreed plan is in
[AGENTS.md](../AGENTS.md) ("Fixed rules"); every difference from upstream le-wm, with its reason,
is in [DEVIATIONS.md](../DEVIATIONS.md).

## Status (17 December 2026)

| Mentor's item | Due | Status |
|---|---|---|
| Four sizes S1-S4, latent 192 | 14 Dec | Done: S4 18,034,478 · S3 6,815,150 · S2 3,285,870 · S1 1,113,646 (`lewm.py count`) |
| Step count in the training config | 17 Dec | Done: 139,380 steps for both fractions (section 1) |
| 25% subset file with its seed | 17 Dec | Done: 4,204 episodes, seed 2026 (section 1). Open: keep 4,204 or use 5,000? |
| GPU and 300-step timing of S1, S2, S3 | 17 Dec | Done: NVIDIA L4 (section 2) |
| Released checkpoint with rate-matched CEM, seeds 42/43/44 | 20 Dec | Done (section 3) |
| Failure rules frozen, checked against seed-42 hand labels | 20 Dec | Frozen v1 (section 4) |
| S1, S2, S3 training (18 runs + S1 2x control) | 21 Dec - 3 Jan | Not started |

## 1. Data split and training length

Split file: [configs/split/pusht_split.json](../configs/split/pusht_split.json), drawn once by
episode with seed 2026 (`lewm.py split`).

- The dataset has 18,685 episodes. 1,868 (10%) are validation episodes, held out of every run.
- 16,817 training episodes remain. The 25% subset is a quarter of them: **4,204 episodes**, the
  same for every size and seed. The 5,000 first estimated from 20,000 episodes would be 29.7%.
- Training length ([configs/grid.yaml](../configs/grid.yaml)): **139,380 gradient steps** for both
  fractions = 10 epochs of the full data (13,938 steps per epoch at batch 128). The 25% runs get
  the same steps, about 40 epochs of the subset (3,499 steps per epoch).

## 2. Timing: 300 training steps on an NVIDIA L4

Colab Pro, L4 (22 GB), 12 CPUs, High RAM off. 300 steps per cell, batch 128, bf16, 6 workers.
Seconds per step:

| Run | Dec 16: upstream data reading | + read only the 4 frames used | + one-image-per-chunk copy (final) | Data wait, final |
|---|---:|---:|---:|---:|
| S1 100% | 0.844 | 0.800 | **0.388** | 67% |
| S1 25% | 0.329 | 0.332 | **0.314** | 38% |
| S2 100% | 0.758 | 0.697 | **0.348** | 36% |
| S2 25% | 0.355 | 0.348 | **0.286** | 17% |
| S3 100% | 0.783 | 0.714 | **0.377** | 4% |
| S3 25% | 0.408 | 0.405 | **0.381** | 4% |

Projected L4 GPU hours for all S1-S3 runs (3 seeds x 2 fractions x 139,380 steps, plus the S1 2x
control), before evaluation:

| | S1 | S2 | S3 | Total |
|---|---:|---:|---:|---:|
| Upstream reading (Dec 16 estimate, 449.4 h; recomputed per cell) | 193.5 | 121.3 | 130.0 | 444.8 |
| Final | 111.6 | 73.6 | 88.1 | **273.3** |

Why it got faster, with training unchanged (details in [DEVIATIONS.md](../DEVIATIONS.md)): the GPU
was waiting for data 50-84% of the time at 100% data. Each clip uses 4 images (every 5th frame),
but upstream's loader read 20 and dropped 16, and the dataset stores images compressed in blocks of
100, so each clip unpacked 100-200 images. Now only the 4 images are read, from a lossless copy of
the file with one image per block. Before every run, 16 clips are built both ways (upstream's
loader on the original file) and must be identical, or training stops; all six runs passed.

Also measured on Dec 16: S1 100% with 11 workers and upstream reading was slower, 1.146 s/step
(88% data wait), so more workers did not help before the read fixes.

Raw files: [timing/20261216-1001__L4__pro_l4.json](timing/20261216-1001__L4__pro_l4.json),
[timing/timing.csv](timing/timing.csv), [timing/w11_s1_d100_train_done.json](timing/w11_s1_d100_train_done.json).
The JSON files of the two later rounds were lost when the Colab runtime reset; their numbers above
were read from each run's `train_done.json` before that.

## 3. Released checkpoint: released CEM vs rate-matched CEM

150 paired start states per seed (same dataset episode and start step for both planners). The
state-based success agrees with the evaluator on all 900 trials. Gains and losses use CEM as the
reference.

| Seed | CEM | Rate-matched | Block-only CEM | Block-only rate-matched | Gained | Lost |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 134 | 130 | 143 | 142 | 4 | 8 |
| 43 | 127 | 128 | 140 | 143 | 11 | 10 |
| 44 | 129 | 119 | 141 | 141 | 6 | 16 |
| Total | 390 | 377 | 424 | 426 | 21 | 34 |

Official success: **86.7% with released CEM, 83.8% with rate-matched CEM.** An earlier CEM run of the
same seeds gave 130/127/133, the same total (GPU runs vary slightly between repeats).

Raw files: [eval/](eval/), one folder per planner and seed (`released__<planner>__e<seed>`), each
with `summary.json` and `episodes.csv` (150 episodes). `released__cem__e42__noglobalseed` is the
earlier seed-42 run without the global seed; it does not count.

## 4. Failure rules, frozen v1

The classifier and hand mapping of
[lewm_harness/failures.py at 91fdec0](https://github.com/Afras99/lewm-experiments/blob/91fdec0f7785c5158321de4c13eeca9c689cbe74/lewm_harness/failures.py),
unchanged, including the residual "far" category. No threshold tuning. Counts by final failure
type, seeds 42-44:

| Planner | Pusher only | Wrong angle | Near miss | Pushed away | Barely moves | Stall | Far |
|---|---:|---:|---:|---:|---:|---:|---:|
| CEM | 26 | 4 | 11 | 6 | 2 | 9 | 2 |
| Rate-matched | 33 | 2 | 12 | 13 | 2 | 8 | 3 |

Seed 42 against the [hand labels](hand_labels_seed42.csv) (1-based episodes): 16/20 overall and
16/16 for episodes that failed in both, under the existing many-to-one mapping. Four A labels
became successes in the rerun (14, 34, 80, 145): this compares reruns, not identical trajectories.

| Hand | State | Episodes |
|---|---|---|
| A | pusher_only | 6, 49, 82, 128, 147 |
| A | near_miss | 64, 75 |
| F | pusher_only | 67, 93 |
| B | near_miss | 92 |
| B | wrong_angle | 127 |
| D | pushed_away | 15, 70, 111 |
| C | stall | 112 |
| G | barely_moves | 55 |

Raw files: [review_dec16/](review_dec16/) (`agreement.csv`, `comparison.csv`, the frozen
classifier `frozen_rules.py` and the audit script `run_audit.py`).

## 5. Open questions

- 25% subset: keep 4,204 episodes (exactly 25%) or use 5,000 (29.7%)? Mentor's call.
- Deterministic GPU kernels (`deterministic: warn` in grid.yaml): keep, or turn off for speed?
- Data workers: stay at upstream's 6.

## 6. Size study results

Not started. Tables will be generated here by `lewm.py tables` (results/tables/) once runs finish.
