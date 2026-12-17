# Experiment log

Append-only, written by the code. One line per training session, evaluation or note; newest at the bottom.
Results are summarised in RESULTS.md. Columns: id = run or eval id; where = its files; harness commit = the code version that produced it (-dirty: uncommitted changes).

| when (UTC) | kind | id | result | where | harness commit |
|---|---|---|---|---|---|
| 2026-12-17 17:59 | note | - | Released checkpoint, seeds 42/43/44, 150 episodes each (Colab L4, 16 Dec): CEM 134/127/129, rate-matched CEM 130/128/119; files results/eval/released__*. Logged late: the Colab log lines were lost with the runtime. |  | d540467-dirty |
| 2026-12-17 17:59 | note | - | Failure rules frozen v1 (16 Dec) = lewm_harness/failures.py at 91fdec0, no tuning; seed-42 agreement 16/16 on shared failures (results/RESULTS.md section 4). |  | d540467-dirty |
| 2026-12-17 17:59 | note | - | 300-step L4 timing (16 Dec): upstream reading S1/S2/S3 100% 0.844/0.758/0.783 s/step; with 4-frame reads + one-image-per-chunk copy 0.388/0.348/0.377; grid 445 -> 273 GPU h (results/RESULTS.md section 2). |  | d540467-dirty |
| 2026-12-17 17:59 | note | - | Open: 25% subset 4,204 episodes (exact 25%) vs 5,000 (29.7%); question for the mentor. |  | d540467-dirty |
| 2026-12-17 18:49 | note | - | Correction to the 17 Dec timing note: before the speed fixes the grid projects to 469.2 GPU h (Dec 16 measurements, corrected S1-control formula), not 445 h; 444.8 h was the 4-frame-reads-only round. Final 273.3 h unchanged. Final report recovered from the notebook: results/timing/20261216-2201__L4__pro_l4_frames.txt. |  | e32f0e9-dirty |
