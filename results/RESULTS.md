# Results: how small can LeWorldModel get before planning on Push-T breaks?

**Start here.** The table below gives every result in one line, with a link to its detail section
further down this page. Each section links its raw files (`eval/`, `timing/`, `review_dec16/`,
`tables/`). Other files: the plan is [AGENTS.md](../AGENTS.md), differences from upstream
le-wm are [DEVIATIONS.md](../DEVIATIONS.md), and [EXPERIMENTS.md](EXPERIMENTS.md) is the run log
the code writes automatically (when, which run, which code version).

## Summary (2 January 2027)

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
| S1-S4 training (24 runs + S1 and S2 2x controls) | 21 Dec - 3 Jan | All done, 3 training seeds per cell. Planning breaks at **S2** at both data fractions and with both planners. The rule uses official success; on block-only success only S1 is more than 10 points below S4. With 2x steps (one seed each, released CEM), S2 stays below the line fixed in advance (256, line 263) but comes within 10 points of S4; S1 more than doubles (72 to 165 of 300), so it looks undertrained at this step count | [5](#5-size-study-results) |
| Near-goal test, 100% data | 10 Jan | From S4 to S2 the models lose precision on the **pusher**, not on the block: the smallest pusher shift ranked correctly 90% of the time goes from 6 to 15 units, while block position and angle stay at 2 (3 training seeds) | [6](#6-near-goal-test) |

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

All three training seeds are in: every S1-S4 cell has 3 training seeds on the same 300 start states.

### Headline: where planning breaks

Mean success in % over 3 training seeds, with the 95% bootstrap interval (training seeds and start
states resampled together). The difference from S4 is in points and paired on start states.

Released CEM:

| Data | Size | Official success | Block-only success | Official, minus S4 | Breaks |
|---|---|---:|---:|---:|---|
| 100% | S4 | 93.9 (91.6-96.1) | 97.4 (95.7-99.0) |  |  |
| 100% | S3 | 90.2 (86.4-93.7) | 96.0 (94.0-97.8) | -3.7 (-7.6 to -0.3) | no |
| 100% | S2 | 80.3 (76.2-84.3) | 92.1 (89.1-94.9) | -13.6 (-17.8 to -9.7) | **yes** |
| 100% | S1 | 23.4 (15.6-31.2) | 66.9 (61.1-72.6) | -70.4 (-78.4 to -62.3) | **yes** |
| 25% | S4 | 90.0 (86.9-93.0) | 95.0 (92.7-97.1) |  |  |
| 25% | S3 | 83.3 (78.9-87.4) | 92.9 (90.2-95.3) | -6.7 (-11.2 to -2.3) | no |
| 25% | S2 | 71.0 (66.6-75.2) | 89.7 (86.2-92.9) | -19.0 (-23.6 to -14.6) | **yes** |
| 25% | S1 | 14.2 (10.3-18.3) | 63.2 (57.3-68.9) | -75.8 (-80.4 to -70.9) | **yes** |

Rate-matched CEM:

| Data | Size | Official success | Block-only success | Official, minus S4 | Breaks |
|---|---|---:|---:|---:|---|
| 100% | S4 | 91.2 (88.1-94.0) | 96.4 (93.6-98.7) |  |  |
| 100% | S3 | 85.6 (81.8-89.0) | 96.0 (93.8-97.9) | -5.7 (-9.7 to -1.7) | no |
| 100% | S2 | 73.0 (66.3-79.4) | 90.7 (87.4-93.6) | -18.2 (-25.2 to -11.6) | **yes** |
| 100% | S1 | 18.2 (13.7-23.2) | 63.8 (58.1-69.3) | -73.0 (-78.2 to -67.2) | **yes** |
| 25% | S4 | 83.0 (78.9-86.9) | 94.6 (91.9-96.9) |  |  |
| 25% | S3 | 79.0 (72.4-84.7) | 92.1 (88.6-95.1) | -4.0 (-10.7 to 2.1) | no |
| 25% | S2 | 63.8 (58.2-69.1) | 86.0 (82.1-89.6) | -19.2 (-25.1 to -13.3) | **yes** |
| 25% | S1 | 12.9 (9.7-16.1) | 60.1 (54.3-65.7) | -70.1 (-74.8 to -65.1) | **yes** |

**By the rule fixed before the results, planning breaks at S2 (3.3M parameters) in all four cases**
(both data fractions, both planners): S2 is the largest size more than 10 points below S4 with an
interval that excludes zero. S1 is below the same line in all four cases. S3 does not break: it is 3.7
to 6.7 points below S4, and the interval excludes zero in three of the four cases (not at 25% data with
rate-matched CEM).

The rule uses official success, which needs the pusher at its goal too; block-only success leaves the
pusher out. On block-only success S2 is 5.3 to 8.6 points below S4 in the four cases, and only S1 is more
than 10 points below (30.6 to 34.4). This is a description of the table, not a second verdict.

The step-count controls below matter for how both S1 and S2 are read: with twice the steps and released
CEM, the one S2 run is 8.6 points below the S4 mean, inside the 10-point line (16.6 points below with
rate-matched CEM).

### Per run

Successes out of 300 (eval seeds 42 and 43, 150 starts each, the same starts for every model):

| Run | CEM official | CEM block-only | Rate-matched official | Rate-matched block-only |
|---|---:|---:|---:|---:|
| `s1_d100_t0` | 72 | 193 | 46 | 187 |
| `s1_d100_t1` | 47 | 197 | 51 | 185 |
| `s1_d100_t2` | 92 | 212 | 67 | 202 |
| `s2_d100_t0` | 244 | 280 | 235 | 275 |
| `s2_d100_t1` | 243 | 275 | 219 | 272 |
| `s2_d100_t2` | 236 | 274 | 203 | 269 |
| `s3_d100_t0` | 277 | 290 | 254 | 286 |
| `s3_d100_t1` | 263 | 287 | 256 | 288 |
| `s3_d100_t2` | 272 | 287 | 260 | 290 |
| `s4_d100_t0` | 281 | 291 | 270 | 283 |
| `s4_d100_t1` | 282 | 292 | 275 | 292 |
| `s4_d100_t2` | 282 | 294 | 276 | 293 |
| `s1_d025_t0` | 42 | 192 | 35 | 172 |
| `s1_d025_t1` | 51 | 198 | 41 | 188 |
| `s1_d025_t2` | 35 | 179 | 40 | 181 |
| `s2_d025_t0` | 215 | 264 | 201 | 263 |
| `s2_d025_t1` | 210 | 272 | 191 | 255 |
| `s2_d025_t2` | 214 | 271 | 182 | 256 |
| `s3_d025_t0` | 250 | 280 | 244 | 276 |
| `s3_d025_t1` | 242 | 277 | 219 | 271 |
| `s3_d025_t2` | 258 | 279 | 248 | 282 |
| `s4_d025_t0` | 267 | 286 | 255 | 285 |
| `s4_d025_t1` | 273 | 286 | 246 | 280 |
| `s4_d025_t2` | 270 | 283 | 246 | 286 |

Failures by type, CEM:

| Run | Pusher only | Wrong angle | Near miss | Pushed away | Barely moves | Stall | Far |
|---|---:|---:|---:|---:|---:|---:|---:|
| `s1_d100_t0` | 73 | 15 | 3 | 54 | 25 | 42 | 16 |
| `s1_d100_t1` | 86 | 18 | 2 | 63 | 22 | 43 | 19 |
| `s1_d100_t2` | 77 | 7 | 5 | 54 | 9 | 37 | 19 |
| `s2_d100_t0` | 23 | 3 | 11 | 10 | 1 | 7 | 1 |
| `s2_d100_t1` | 16 | 3 | 17 | 8 | 0 | 8 | 5 |
| `s2_d100_t2` | 23 | 2 | 9 | 14 | 0 | 13 | 3 |
| `s3_d100_t0` | 6 | 5 | 2 | 6 | 0 | 3 | 1 |
| `s3_d100_t1` | 13 | 1 | 7 | 7 | 1 | 7 | 1 |
| `s3_d100_t2` | 8 | 0 | 7 | 6 | 1 | 5 | 1 |
| `s4_d100_t0` | 7 | 2 | 2 | 4 | 0 | 3 | 1 |
| `s4_d100_t1` | 8 | 0 | 6 | 2 | 0 | 2 | 0 |
| `s4_d100_t2` | 9 | 0 | 6 | 1 | 1 | 1 | 0 |
| `s1_d025_t0` | 93 | 23 | 0 | 51 | 25 | 49 | 17 |
| `s1_d025_t1` | 88 | 14 | 2 | 56 | 27 | 42 | 20 |
| `s1_d025_t2` | 88 | 16 | 0 | 63 | 32 | 46 | 20 |
| `s2_d025_t0` | 30 | 4 | 12 | 15 | 5 | 12 | 7 |
| `s2_d025_t1` | 38 | 3 | 7 | 21 | 1 | 15 | 5 |
| `s2_d025_t2` | 36 | 6 | 8 | 17 | 1 | 13 | 5 |
| `s3_d025_t0` | 12 | 4 | 10 | 10 | 1 | 9 | 4 |
| `s3_d025_t1` | 18 | 3 | 6 | 17 | 1 | 12 | 1 |
| `s3_d025_t2` | 13 | 0 | 13 | 6 | 1 | 8 | 1 |
| `s4_d025_t0` | 10 | 2 | 6 | 8 | 1 | 4 | 2 |
| `s4_d025_t1` | 9 | 2 | 3 | 7 | 0 | 3 | 3 |
| `s4_d025_t2` | 7 | 2 | 9 | 6 | 2 | 2 | 2 |

Failures by type, rate-matched CEM:

| Run | Pusher only | Wrong angle | Near miss | Pushed away | Barely moves | Stall | Far |
|---|---:|---:|---:|---:|---:|---:|---:|
| `s1_d100_t0` | 85 | 22 | 1 | 58 | 25 | 50 | 13 |
| `s1_d100_t1` | 93 | 16 | 0 | 49 | 31 | 41 | 19 |
| `s1_d100_t2` | 92 | 18 | 2 | 49 | 25 | 27 | 20 |
| `s2_d100_t0` | 22 | 1 | 17 | 11 | 0 | 10 | 4 |
| `s2_d100_t1` | 40 | 2 | 14 | 12 | 3 | 6 | 4 |
| `s2_d100_t2` | 49 | 4 | 9 | 17 | 5 | 9 | 4 |
| `s3_d100_t0` | 18 | 2 | 11 | 6 | 2 | 7 | 0 |
| `s3_d100_t1` | 21 | 1 | 9 | 5 | 0 | 7 | 1 |
| `s3_d100_t2` | 21 | 0 | 7 | 6 | 2 | 2 | 2 |
| `s4_d100_t0` | 10 | 2 | 4 | 6 | 1 | 3 | 4 |
| `s4_d100_t1` | 12 | 0 | 4 | 5 | 1 | 3 | 0 |
| `s4_d100_t2` | 8 | 0 | 5 | 6 | 0 | 3 | 2 |
| `s1_d025_t0` | 72 | 19 | 0 | 70 | 35 | 49 | 20 |
| `s1_d025_t1` | 96 | 21 | 1 | 55 | 23 | 45 | 18 |
| `s1_d025_t2` | 84 | 13 | 1 | 67 | 32 | 49 | 14 |
| `s2_d025_t0` | 38 | 3 | 11 | 16 | 3 | 15 | 13 |
| `s2_d025_t1` | 39 | 2 | 9 | 24 | 4 | 23 | 8 |
| `s2_d025_t2` | 48 | 3 | 14 | 19 | 2 | 27 | 5 |
| `s3_d025_t0` | 16 | 4 | 8 | 12 | 2 | 8 | 6 |
| `s3_d025_t1` | 36 | 3 | 10 | 18 | 3 | 8 | 3 |
| `s3_d025_t2` | 22 | 4 | 6 | 9 | 0 | 6 | 5 |
| `s4_d025_t0` | 20 | 1 | 2 | 12 | 1 | 7 | 2 |
| `s4_d025_t1` | 20 | 1 | 9 | 12 | 1 | 9 | 2 |
| `s4_d025_t2` | 27 | 1 | 3 | 11 | 2 | 9 | 1 |

All six seed-0 S1-S3 runs trained and were evaluated on NVIDIA L4 (RunPod), code at `20b7a81`. Hours per run, with
validation: S1 8.1 / 12.2, S2 9.7 / 13.9, S3 15.5 / 18.1 (100% / 25% data). Three of the
six S4 runs were trained and evaluated by Sreedath's team, code at `d6ff03f`: `s4_d100_t0` on an H100,
`s4_d100_t1` and `s4_d025_t0` on A100s. The other three (`s4_d025_t1`, `s4_d100_t2`, `s4_d025_t2`) are
ours, on L4, described under seeds 1 and 2 below.

Training seed 1: all seven runs (S1-S3 at 100% and 25%, and S4 at 25%) trained and were evaluated on
NVIDIA L4 (RunPod), one pod per run with 16-18 vCPUs, code at `20b7a81`. Hours per run, with
validation: S1 11.3 / 14.8, S2 10.5 / 14.2, S3 15.1 / 18.8 (100% / 25% data), S4 25% 29.9. `s4_d100_t1` is
the team's run.

Training seed 2: all eight runs (S1-S4 at 100% and 25%) trained and were evaluated on NVIDIA L4
(RunPod), code at `20b7a81`. Hours per run, with validation: S1 11.8 (100%), S2 11.9 / 13.6 (100% / 25%),
S3 16.2 (100%), S4 27.8 / 32.7. The training log lines of `s1_d025_t2`, `s3_d025_t2` and the two 2x
controls were not in the results bundle, so their hours are not given. Evaluations of `s3_d025_t2`,
`s1_d025_t2` and both 2x controls ran on a different L4 pod from the saved final weights; the reasons
are in [EXPERIMENTS.md](EXPERIMENTS.md).

### Step-count controls: twice the training steps

One training seed each (seed 0, 100% data, 278,760 steps instead of 139,380), outside the "breaks"
rule. Successes out of 300:

| Run | CEM official | CEM block-only | Rate-matched official | Rate-matched block-only |
|---|---:|---:|---:|---:|
| `s2_d100_t0` | 244 | 280 | 235 | 275 |
| `s2_d100_t0_x2` | 256 | 288 | 224 | 274 |
| `s1_d100_t0` | 72 | 193 | 46 | 187 |
| `s1_d100_t0_x2` | 165 | 250 | 125 | 238 |
| `s4_d100_t0` | 281 | 291 | 270 | 283 |

- **S2:** the reading was written before the run started ([EXPERIMENTS.md](EXPERIMENTS.md), 28 Dec): 263
  or more of 300 with released CEM would mean our claim has to be about this number of steps and not
  about the size alone. It got **256**, below that line: it closes 12 of the 37-start gap to `s4_d100_t0`. With
  rate-matched CEM it got 224, against 235 at the normal length. Note that 256 is 25 starts (8.3 points)
  below `s4_d100_t0`, inside the 10-point line of the "breaks" rule; with rate-matched CEM it is 46 starts
  (15.3 points) below.
- **S1:** twice the steps raise it from 72 to **165** with released CEM and from 46 to 125 with
  rate-matched CEM. This suggests S1 is undertrained at the study's step count, so its numbers above
  hold for 139,380 steps, not for the size alone. It stays well below `s4_d100_t0` (281 and 270). No reading
  was fixed in advance for this control.
- Both are single seeds, and S4 was not trained for twice the steps, so these show a direction, not a
  measured effect with an interval.

Failures by type for the controls:

| Run, planner | Pusher only | Wrong angle | Near miss | Pushed away | Barely moves | Stall | Far |
|---|---:|---:|---:|---:|---:|---:|---:|
| `s1_d100_t0_x2`, CEM | 59 | 6 | 11 | 18 | 5 | 27 | 9 |
| `s1_d100_t0_x2`, rate-matched | 84 | 6 | 4 | 27 | 5 | 33 | 16 |
| `s2_d100_t0_x2`, CEM | 22 | 1 | 5 | 8 | 1 | 5 | 2 |
| `s2_d100_t0_x2`, rate-matched | 34 | 5 | 10 | 17 | 2 | 6 | 2 |

### Success by start state: seen in training or not

Upstream's evaluator draws the 300 start states from the whole dataset, so 33 are from validation
episodes (14 for eval seed 42, 19 for 43) and 267 from training episodes. The 100% runs trained on the
episodes of all 267. The 25% runs trained on the episodes of 64; the other 236 are the 33 validation
starts plus 203 from training episodes outside the 25% subset.

Official success in %, mean over 3 training seeds. "Seen" = the start is from an episode that run
trained on (267 seen / 33 not at 100%; 64 / 236 at 25%):

| Data | Size | CEM, seen | CEM, not seen | Rate-matched, seen | Rate-matched, not seen |
|---|---|---:|---:|---:|---:|
| 100% | S4 | 93.8 | 94.9 | 91.4 | 89.9 |
| 100% | S3 | 90.3 | 89.9 | 86.1 | 80.8 |
| 100% | S2 | 80.5 | 78.8 | 73.9 | 65.7 |
| 100% | S1 | 23.3 | 24.2 | 18.2 | 18.2 |
| 25% | S4 | 91.1 | 89.7 | 83.9 | 82.8 |
| 25% | S3 | 88.5 | 81.9 | 81.2 | 78.4 |
| 25% | S2 | 78.1 | 69.1 | 67.2 | 62.9 |
| 25% | S1 | 18.2 | 13.1 | 12.0 | 13.1 |

The 64 starts are not a random comparison for the 25% runs: in most cases they are easier by
themselves. The 100% runs trained on the 64 and on most of the 236, and still show:

| Size (100% runs) | CEM, the 64 | CEM, the 236 | Rate-matched, the 64 | Rate-matched, the 236 |
|---|---:|---:|---:|---:|
| S4 | 95.8 | 93.4 | 91.1 | 91.2 |
| S3 | 91.7 | 89.8 | 89.6 | 84.5 |
| S2 | 87.5 | 78.4 | 76.6 | 72.0 |
| S1 | 25.0 | 23.0 | 15.6 | 18.9 |

These are means without intervals, and 33 starts is a small group: one outcome is about 1 point of
a 3-seed mean there. Block-only numbers and the 2x controls are in [tables/start_split.md](tables/start_split.md).

Raw files: [eval/](eval/), one folder per run, planner and eval seed. `lewm.py tables` writes
[tables/cells.md](tables/cells.md) (every cell with intervals and failure types),
[tables/start_split.md](tables/start_split.md) and [tables/per_eval.csv](tables/per_eval.csv).

## 6. Near-goal test

Can a frozen model still tell a small error from the goal? The settings and the reading were fixed in
[EXPERIMENTS.md](EXPERIMENTS.md) (2 Jan) before any model was run, and after the three-seed results of
section 5 were known. It is outside the "breaks" rule.

300 goal states from validation episodes; one thing shifted at a time (block position, block angle or pusher
position); each state drawn in the simulator without stepping the physics, 51,874 pictures, the same for every
model. The cost is the planner's own: the squared distance between the encoded shifted state and the encoded
goal. A shift of d is ranked correctly if it costs more than a shift of d/2, over all pairs of directions.

Smallest d ranked correctly at least 90% of the time, mean curve of 3 training seeds (each seed alone in
brackets), 100% data:

| Size | Block position (units) | Block angle (degrees) | Pusher position (units) |
|---|---:|---:|---:|
| S4 | 2 (2, 2, 2) | 2 (2, 2, 2) | 6 (6, 8, 6) |
| S3 | 2 (2, 2, 2) | 2 (2, 2, 2) | 8 (8, 8, 8) |
| S2 | 2 (2, 2, 2) | 2 (2, 2, 2) | **15** (15, 15, 15) |
| S1 | 2 (2, 2, 2) | 2 (2, 2, 2) | above 40 (all three) |
| Official limit | 20 | 20 | 20 |

![Share of shifts ranked correctly, by size and kind of shift](near_goal/curves.png)

Share ranked correctly in %, and the difference from S4 in points with its 95% interval (goal states and
training seeds resampled together, paired on goal states):

| Shift | S4 | S3, minus S4 | S2, minus S4 | S1, minus S4 |
|---|---:|---:|---:|---:|
| Pusher, 6 units | 90.4 | -2.1 (-3.2 to -0.9) | **-8.7 (-10.2 to -7.2)** | -24.7 (-26.8 to -22.6) |
| Pusher, 20 units | 98.8 | -0.2 (-0.6 to 0.4) | -3.5 (-4.6 to -2.6) | -22.7 (-24.4 to -21.0) |
| Block position, 2 units | 95.5 | -1.1 (-2.0 to -0.2) | -1.6 (-2.4 to -0.7) | -3.8 (-5.0 to -2.5) |
| Block angle, 2 degrees | 98.1 | -0.9 (-2.0 to 0.2) | -2.1 (-3.8 to -0.6) | -3.5 (-5.4 to -1.8) |

- **Reading fixed in advance:** the pusher limit grows from S4 to S2 and the block limits do not, so S2 is
  losing the pusher in its representation. The same-direction curves give the same answer (pusher 4 units for
  S4, 10 for S2; block 2 for both).
- 2 is the smallest shift tested, so a block limit of 2 means "2 or less". At 2 units and 2 degrees S2 and S1 are slightly below S4, far less than for the pusher.
- S1 ranks pusher shifts of 20 units, the official limit, correctly only 76.1% of the time.
- The test covers the encoder and the cost. It does not test the predictor or the search, so it does not show
  that they are intact, and it does not by itself explain the starts where the block never arrives.

### Separate check (2 Jan)

Done with code that does not use the test's own ([near_goal/check/](near_goal/check/), output in
[output.txt](near_goal/check/output.txt)):

- **Weights:** the file hash of the ten runs from the private bucket matches the hash the bucket shows for that
  run (first 8 characters); `s4_d100_t0` and `s4_d100_t1` are byte-identical to the files in the team's release.
- **Cost:** for 24 pictures per run, the cost equals the one from upstream's own `get_cost` (within 0.01%).
- **Shifts:** measured from the pixels of 2,500 pictures, bodies moved by the planned amount (average error 0.3
  to 0.5 units, 0.9 degrees) and the other body stayed in place. 382 of 400 pictures are identical to the
  simulator's normal set-state path; the other 18 differ in 2 to 6 pixels at an edge.
- **Numbers:** a plain recount gives the same main curves, and a second bootstrap the same intervals within 0.1.
- **Not checked:** the predictor, the search, and the encoding on a GPU (this ran on a CPU).

One variant, run after the result and not part of the fixed reading: in a real evaluation the goal picture comes
from the dataset, whose images are slightly different from a fresh drawing (compression). With those goal
pictures every limit is larger:

| Size | Block position | Block angle | Pusher position |
|---|---:|---:|---:|
| S4 | 4 | 2 | 10 |
| S3 | 4 | 2 | 10 |
| S2 | 4 | 4 | **20** |
| S1 | 6 | 4 | above 40 |

The pusher is still where S2 loses most, and its limit then equals the official 20 units. S2's block angle limit
also moves one step, from 2 to 4 degrees, far inside the official 20, so "the block is not affected at all"
would be too strong.

Raw files: [near_goal/](near_goal/): `curves.csv` (every size, kind and d, both measures), `per_goal.csv.gz`
(every goal and run) and `goals.csv`. Made by `lewm.py near-goal` on a CPU.
