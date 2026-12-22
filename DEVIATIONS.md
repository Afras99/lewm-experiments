# Where this study differs from upstream le-wm, and why

Rule: follow upstream [le-wm](https://github.com/lucas-maes/le-wm) at `8edfeb3` (its `config/train/lewm.yaml`,
`config/train/data/pusht.yaml`, `config/eval/pusht.yaml`, `train.py`, `eval.py`) wherever possible.
Every difference is listed here with its reason. A difference is one of:

- **Plan**: required by the study plan (fixed 10 and 14 December 2026).
- **Infra**: needed to run on Colab (disconnects, Drive, RAM). Does not change what is trained.
- **Speed**: makes the same computation faster. Same samples, same gradients.
- **Repro**: added so runs can be repeated and checked.

## Kept exactly as upstream

Optimizer AdamW, lr 5e-5, weight decay 1e-3, gradient clip 1.0, batch size 128, bf16 mixed precision
(upstream `bf16` is Lightning's alias for `bf16-mixed`), history 3 frames, 1 prediction, frameskip 5,
image size 224, SIGReg weight 0.09 (17 knots, 1024 projections), the S4 architecture, the transforms
(ImageNet normalisation, resize, z-scored actions/proprio/state from the whole dataset), `drop_last`,
`num_sanity_val_steps=1`, validation after every epoch, 6 DataLoader workers (on a machine with at
least 6 CPUs), prefetch 3 (on a machine with at least 24 GB RAM), released CEM (300 samples, top 30,
30 iterations, horizon 5, receding horizon 5, action block 5), eval budget 50 steps, start states drawn
as in `eval.py`, `max_episode_steps = 2 x eval_budget`, dataset `pusht_expert_train` (the `.h5` file
the upstream README describes and the released dataset provides).

## Differences

| What | Upstream | Here | Kind | Why |
|---|---|---|---|---|
| Model sizes | S4 only | S1, S2, S3 + S4 (`configs/model/`), latent 192 in all | Plan | The research question: where planning breaks as the model shrinks. |
| Training length | `max_epochs: 100` | `max_steps: 139,380` (10 epochs of the 100% data), same for 25% runs, `max_epochs: -1` | Plan | The paper trains Push-T for 10 epochs; a fixed step count gives 100% and 25% runs the same number of updates. Steps only, because a `max_epochs` cap ended a resumed run early (1056 of 1070 steps in a CPU test). |
| Train/val split | random 90/10 split of *clips* with the train seed | one 90/10 split of *episodes*, seed 2026, saved in `configs/split/pusht_split.json` | Plan | The same validation episodes are used for both fractions and every seed. A clip split puts neighbouring clips of one episode on both sides and changes with the seed. |
| Data fraction | all | 100% and 25% of training episodes (4,204 episodes, by episode) | Plan | Second axis of the study. 25% of 16,817 training episodes, not the 5,000 first estimated from 20,000. |
| Train seed | 3072 | 0, 1, 2 | Plan | Three training seeds per cell. |
| Seeding | seeds only the shuffle generator | `pl.seed_everything(seed)` before the model is built | Repro | Upstream's weight init and SIGReg projections were unseeded: two runs with the same seed started from different weights. Changes nothing else. |
| Deterministic kernels | off | `deterministic: warn` (cuDNN/cuBLAS deterministic) | Repro | Asked for reproducible seeds. Can be slightly slower on GPU; GPU results still vary slightly between runs (seen in evaluation). Remove if it costs too much time. |
| Checkpoints | `weights_epoch_N.pt` every epoch | `last.ckpt` every 500 steps + `epoch_end.ckpt` every epoch (latest only, with optimizer state), on Drive; `weights_final.pt` at the end | Infra | Resume after a Colab disconnect, losing at most 500 steps; plus a checkpoint on Drive every epoch. Per-epoch weights are off only to stay under ~1 GB of Drive. |
| Resume | not supported | automatic from the newer checkpoint | Infra | Full runs are longer than a Colab session. Resumed runs keep the exact step count, but the shuffle order restarts, so they are not bit-identical to uninterrupted runs. |
| Workers / prefetch | 6 / 3 | 6 / 3 when the machine allows, else fewer workers / prefetch 2 | Infra | Free Colab (2 CPUs, 12 GB) was OOM-killed at 6 x 3. Only changes how fast batches arrive, never which batches. |
| Pixel reads | reads all 20 frames of a clip, keeps every 5th | reads only those 4 frames (`train.strided_reads`) | Speed | Most of each training step was spent waiting for data. Same frames, same values; `train.py` compares it with upstream's read on 16 real clips before every run and stops if anything differs. |
| lancedb after-fork warning | printed in every forked DataLoader worker | silenced in the parent before training (`_quiet_forked_workers` in `train.py`) | Infra | The warning goes through Lightning's rich console; a worker forked while the progress bar holds that console's lock blocks forever. It hung a Colab timing run at step 0 (stack dump in rich/console.py under lancedb's fork hook). Only the message is dropped; training is unchanged. |
| Dataset file layout | `pixels` stored 100 images per compressed chunk | `lewm.py rechunk` (once per machine) writes `pusht_expert_train.frames.h5`: same values, same Blosc settings, one image per chunk; training uses it when present (`train.frames_file`) | Speed | HDF5 decompresses whole chunks, so each clip (4 frames) decompressed 100-200 images; that was most of the data wait. The copy is verified frame-by-frame on a sample when written, and `train.py` compares 16 clips from it with upstream's read of the original file before every run. |
| Package versions | not pinned beyond top-level packages | `requirements.lock`: all packages exact, as resolved on 16 Dec 2026 (torch 2.14.1) | Repro | Pods set up weeks apart must install the same software as the Colab timing and evaluations. |
| Shared store | — | a side process copies checkpoints and logs to a private Hugging Face bucket every 10 min (`lewm_harness/store.py`) | Infra | RunPod disks are deleted with the pod. Runs outside the training process; training is unchanged. |
| W&B logging | config-dependent | off by default | Infra | Not needed; can be turned on in `grid.yaml`. |
| Rate-matched CEM | — | one action per 5-step block, held; all else as released CEM | Plan | Second planner (arXiv 2611.41001), separates search from model. |
| Evaluation size | 50 episodes, seed 42 | 150 episodes per seed, seeds 42 and 43 (released checkpoint also 44) | Plan | 300 paired start states per model and planner; three seeds for the released checkpoint. |
| Logged outcomes | success only | also block-only success, final errors, failure types from simulator state | Plan | The study's outcome measures. Success itself is computed exactly as upstream's evaluator does (checked: 0 mismatches on 900 episodes). |
