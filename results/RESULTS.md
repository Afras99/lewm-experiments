# Results: how small can LeWorldModel get before planning on Push-T breaks?

**Start here.** The table below gives every result in one line, with a link to its detail section
further down this page. Each section links its raw files (`eval/`, `timing/`, `review_dec16/`,
later `tables/`). Other files: the plan is [AGENTS.md](../AGENTS.md), differences from upstream
le-wm are [DEVIATIONS.md](../DEVIATIONS.md), and [EXPERIMENTS.md](EXPERIMENTS.md) is the run log
the code writes automatically (when, which run, which code version).

## Summary (30 December 2026)

| Item | Due | Result in one line | Details |
|---|---|---|---|
| Four sizes, latent 192 | 14 Dec | S4 18.0M (released) · S3 6.8M · S2 3.3M · S1 1.1M parameters | [AGENTS.md](../AGENTS.md) |
| Step count | 17 Dec | 139,380 steps for both 100% and 25% data (10 epochs of 100%) | [1](#1-data-split-and-training-length) |
| 25% subset with seed | 17 Dec | 4,204 episodes, seed 2026; 1,868 validation episodes held out | [1](#1-data-split-and-training-length) |
| GPU, 300-step timing | 17 Dec | NVIDIA L4: S1 / S2 / S3 = 0.39 / 0.35 / 0.38 s/step at 100% data; all S1-S3 runs ≈ 273 GPU h (469 h before the speed fixes) | [2](#2-timing-300-training-steps-on-an-nvidia-l4) |
| RunPod GPU, 300-step timing | 23 Dec | RTX 3090: S1 / S2 / S3 = 0.29 / 0.28 / 0.30 s/step at 100% data; all S1-S3 runs ≈ 222 GPU h | [2](#runpod-rtx-3090-22-dec) |
| Released model, rate-matched CEM | 20 Dec | Success 86.7% with CEM, 83.8% rate-matched (seeds 42/43/44, 450 starts each) | [3](#3-released-checkpoint-released-cem-vs-rate-matched-cem) |
| Failure rules vs seed-42 labels | 20 Dec | Locked, no tuning; 16/16 agree on episodes that failed in both runs | [4](#4-failure-rules-locked) |
| S4, 300-step timing | 28 Dec | RunPod L4: 0.69 s/step at 100% data, 0.67 at 25%; ≈ 26-27 h per run before validation | [2](#s4-on-a-runpod-l4-27-dec) |
| S1-S3 training (18 runs + S1 and S2 2x controls) | 21 Dec - 3 Jan | Training seeds 0 and 1 done: 12 of 18 runs trained and evaluated, plus S4 25% seed 1. Seed 2 and the 2x controls not started | [5](#5-size-study-results) |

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
| Upstream data reading (Dec 16) | 201.6 | 129.3 | 138.3 | 469.2 |
| + read only the 4 frames used | 193.5 | 121.3 | 130.0 | 444.8 |
| + one-image-per-chunk copy (final) | 111.6 | 73.6 | 88.1 | **273.3** |

The Dec 16 report printed 449.4 h for the upstream row: an older version of the projection counted
the S1 2x control as two average S1 runs instead of two S1 100% runs. 469.2 h is the same
measurements with the corrected formula (`lewm_harness/timing.py: project`).

Why it got faster, with training unchanged (details in [DEVIATIONS.md](../DEVIATIONS.md)): the GPU
was waiting for data 54-84% of the time at 100% data (Dec 16). Each clip uses 4 images (every 5th frame),
but upstream's loader read 20 and dropped 16, and the dataset stores images compressed in blocks of
100, so each clip unpacked 100-200 images. Now only the 4 images are read, from a lossless copy of
the file with one image per block. Before every run, 16 clips are built both ways (upstream's
loader on the original file) and must be identical, or training stops; all six runs passed.

Also measured on Dec 16: S1 100% with 11 workers and upstream reading was slower, 1.146 s/step
(88% data wait), so more workers did not help before the read fixes.

Raw files: Dec 16 [timing/20261216-1001__L4__pro_l4.json](timing/20261216-1001__L4__pro_l4.json) and
[timing/timing.csv](timing/timing.csv); final round [timing/20261216-2201__L4__pro_l4_frames.txt](timing/20261216-2201__L4__pro_l4_frames.txt)
(the notebook's printed report; its JSON was lost when the Colab runtime reset); 11-worker test
[timing/w11_s1_d100_train_done.json](timing/w11_s1_d100_train_done.json). The middle round (4-frame
reads only) was read from each run's `train_done.json` before the reset.

### RunPod RTX 3090 (22 Dec)

RunPod Secure Cloud, RTX 3090 (24 GB), 32 vCPUs, 125 GB RAM as listed, $0.52/h with a 150 GB disk.
Same 300 steps, batch 128, bf16, packages from `requirements.lock`, code at `c50af22`. Seconds per step:

| Run | 6 workers | Data wait | Hours per full run | 16 workers |
|---|---:|---:|---:|---:|
| S1 100% | **0.294** | 80% | 11.4 | 0.274 |
| S1 25% | **0.289** | 80% | 11.2 | |
| S2 100% | **0.279** | 69% | 10.8 | 0.311 |
| S2 25% | **0.275** | 66% | 10.6 | |
| S3 100% | **0.298** | 51% | 11.5 | 0.285 |
| S3 25% | **0.283** | 48% | 11.0 | |

All S1-S3 runs: 90.4 + 64.3 + 67.5 = **222.2 GPU hours**, before validation and evaluation. 16
workers gave no consistent gain, so runs keep upstream's 6. The 16-worker test changed only
`num_workers` in `configs/grid.yaml`, hence `-dirty` in the log.

Raw files: [6 workers](timing/20261222-1958__NVIDIA_GeForce_RTX_3090__runpod-3090.json),
[16 workers](timing/20261222-2004__NVIDIA_GeForce_RTX_3090__runpod-3090-w16.json),
[timing/timing.csv](timing/timing.csv).

### S4 on a RunPod L4 (27 Dec)

RunPod Secure Cloud, L4 (24 GB), $0.71/h with a 150 GB disk. 300 steps, batch 128, bf16, 6 workers, code at `20b7a81`.

| Run | Seconds per step | Data wait | Hours per full run |
|---|---:|---:|---:|
| S4 100% | **0.692** | 1% | 26.8 |
| S4 25% | **0.667** | 1% | 25.8 |

Hours are before validation. Raw file: [timing](timing/20261227-0933__L4__runpod-l4-s4.json).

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

## 4. Failure rules, locked

Locked means the rules that name why an episode failed are fixed now, before any small model is
evaluated, and are not changed after seeing its results (decided before seeing any results).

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

Raw files: [review_dec16/](review_dec16/) (`agreement.csv`, `comparison.csv` and the audit script `run_audit.py`
that produced them, using `lewm_harness/failures.py` at commit 91fdec0).

## 5. Size study results

**In progress: training seeds 0 and 1 of 3.** There are no intervals and no "breaks" verdict until
all three seeds are in.

Successes out of 300 (eval seeds 42 and 43, 150 starts each, the same starts for every model):

| Run | CEM official | CEM block-only | Rate-matched official | Rate-matched block-only |
|---|---:|---:|---:|---:|
| `s1_d100_t0` | 72 | 193 | 46 | 187 |
| `s1_d100_t1` | 47 | 197 | 51 | 185 |
| `s2_d100_t0` | 244 | 280 | 235 | 275 |
| `s2_d100_t1` | 243 | 275 | 219 | 272 |
| `s3_d100_t0` | 277 | 290 | 254 | 286 |
| `s3_d100_t1` | 263 | 287 | 256 | 288 |
| `s4_d100_t0` | 281 | 291 | 270 | 283 |
| `s4_d100_t1` | 282 | 292 | 275 | 292 |
| `s1_d025_t0` | 42 | 192 | 35 | 172 |
| `s1_d025_t1` | 51 | 198 | 41 | 188 |
| `s2_d025_t0` | 215 | 264 | 201 | 263 |
| `s2_d025_t1` | 210 | 272 | 191 | 255 |
| `s3_d025_t0` | 250 | 280 | 244 | 276 |
| `s3_d025_t1` | 242 | 277 | 219 | 271 |
| `s4_d025_t0` | 267 | 286 | 255 | 285 |
| `s4_d025_t1` | 273 | 286 | 246 | 280 |

Failures by type, CEM:

| Run | Pusher only | Wrong angle | Near miss | Pushed away | Barely moves | Stall | Far |
|---|---:|---:|---:|---:|---:|---:|---:|
| `s1_d100_t0` | 73 | 15 | 3 | 54 | 25 | 42 | 16 |
| `s1_d100_t1` | 86 | 18 | 2 | 63 | 22 | 43 | 19 |
| `s2_d100_t0` | 23 | 3 | 11 | 10 | 1 | 7 | 1 |
| `s2_d100_t1` | 16 | 3 | 17 | 8 | 0 | 8 | 5 |
| `s3_d100_t0` | 6 | 5 | 2 | 6 | 0 | 3 | 1 |
| `s3_d100_t1` | 13 | 1 | 7 | 7 | 1 | 7 | 1 |
| `s4_d100_t0` | 7 | 2 | 2 | 4 | 0 | 3 | 1 |
| `s4_d100_t1` | 8 | 0 | 6 | 2 | 0 | 2 | 0 |
| `s1_d025_t0` | 93 | 23 | 0 | 51 | 25 | 49 | 17 |
| `s1_d025_t1` | 88 | 14 | 2 | 56 | 27 | 42 | 20 |
| `s2_d025_t0` | 30 | 4 | 12 | 15 | 5 | 12 | 7 |
| `s2_d025_t1` | 38 | 3 | 7 | 21 | 1 | 15 | 5 |
| `s3_d025_t0` | 12 | 4 | 10 | 10 | 1 | 9 | 4 |
| `s3_d025_t1` | 18 | 3 | 6 | 17 | 1 | 12 | 1 |
| `s4_d025_t0` | 10 | 2 | 6 | 8 | 1 | 4 | 2 |
| `s4_d025_t1` | 9 | 2 | 3 | 7 | 0 | 3 | 3 |

Failures by type, rate-matched CEM:

| Run | Pusher only | Wrong angle | Near miss | Pushed away | Barely moves | Stall | Far |
|---|---:|---:|---:|---:|---:|---:|---:|
| `s1_d100_t0` | 85 | 22 | 1 | 58 | 25 | 50 | 13 |
| `s1_d100_t1` | 93 | 16 | 0 | 49 | 31 | 41 | 19 |
| `s2_d100_t0` | 22 | 1 | 17 | 11 | 0 | 10 | 4 |
| `s2_d100_t1` | 40 | 2 | 14 | 12 | 3 | 6 | 4 |
| `s3_d100_t0` | 18 | 2 | 11 | 6 | 2 | 7 | 0 |
| `s3_d100_t1` | 21 | 1 | 9 | 5 | 0 | 7 | 1 |
| `s4_d100_t0` | 10 | 2 | 4 | 6 | 1 | 3 | 4 |
| `s4_d100_t1` | 12 | 0 | 4 | 5 | 1 | 3 | 0 |
| `s1_d025_t0` | 72 | 19 | 0 | 70 | 35 | 49 | 20 |
| `s1_d025_t1` | 96 | 21 | 1 | 55 | 23 | 45 | 18 |
| `s2_d025_t0` | 38 | 3 | 11 | 16 | 3 | 15 | 13 |
| `s2_d025_t1` | 39 | 2 | 9 | 24 | 4 | 23 | 8 |
| `s3_d025_t0` | 16 | 4 | 8 | 12 | 2 | 8 | 6 |
| `s3_d025_t1` | 36 | 3 | 10 | 18 | 3 | 8 | 3 |
| `s4_d025_t0` | 20 | 1 | 2 | 12 | 1 | 7 | 2 |
| `s4_d025_t1` | 20 | 1 | 9 | 12 | 1 | 9 | 2 |

All six seed-0 S1-S3 runs trained and were evaluated on NVIDIA L4 (RunPod), code at `20b7a81`. Hours per run, with
validation: S1 8.1 / 12.2, S2 9.7 / 13.9, S3 15.5 / 18.1 (100% / 25% data). The S4 runs were trained and
evaluated by Sreedath's team (`s4_d100_t0` on an H100, the other two on A100s), code at `d6ff03f`.

Training seed 1: all seven runs (S1-S3 at 100% and 25%, and S4 at 25%) trained and were evaluated on
NVIDIA L4 (RunPod), one pod per run with 16-18 vCPUs, code at `20b7a81`. Hours per run, with
validation: S1 11.3 / 14.8, S2 10.5 / 14.2, S3 15.1 / 18.8 (100% / 25% data), S4 25% 29.9. `s4_d100_t1` is
the team's run.

Where the 300 start states come from: upstream's evaluator draws them from the whole dataset, so 33 are from
validation episodes (14 for eval seed 42, 19 for 43) and 267 from training episodes. The 25% runs trained on
64 of those 267; the 100% runs trained on all of them.

Raw files: [eval/](eval/), one folder per run, planner and eval seed. When all seeds are in,
`lewm.py tables` writes the full tables (every cell, intervals, failure types, success by start state) to [tables/](tables/);
this section then keeps only the headline table and the "breaks" verdict, and links to them.
