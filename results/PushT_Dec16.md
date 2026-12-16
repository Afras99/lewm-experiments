# Push-T released checkpoint • 16 December 2026

[Fixed split](../configs/split/pusht_split.json) and [training config](../configs/grid.yaml). Seed 2026. Of 18,685 episodes, 1,868 are held out, leaving 16,817 training episodes. A quarter gives 4,204. The proposed 5,000 would give 29.7%. Use the same validation set and 139,380 steps for both. Confirm fraction before launching.

## L4 timing

300 steps per cell, 6 workers. Seconds estimated from measured step times, excluding setup.

|Size|Full s/step|Quarter s/step|Full seconds|Quarter seconds|
|---|---:|---:|---:|---:|
|S1|0.844|0.329|253|99|
|S2|0.758|0.355|227|106|
|S3|0.783|0.408|235|122|

Projected 449.4 GPU hours including S1 control, before evaluations. Check Drive mounting and LEWM_ROOT before training.

## Planner comparison

150 paired starts per seed. Dataset episode and start step match in order. State and evaluator success agree on all 900 trials. Gains and losses use CEM as reference.

|Seed|CEM|Rate matched|Block only CEM|Block only matched|Gained|Lost|
|---|---:|---:|---:|---:|---:|---:|
|42|134|130|143|142|4|8|
|43|127|128|140|143|11|10|
|44|129|119|141|141|6|16|
|Total|390|377|424|426|21|34|

Official success fell from 86.7% to 83.8%. Earlier CEM counts of 130, 127, 133 had the same total. Use the current paired runs for this comparison.

## Frozen rules v1

Use [this exact classifier and hand mapping](https://github.com/Afras99/lewm-experiments/blob/91fdec0f7785c5158321de4c13eeca9c689cbe74/lewm_harness/failures.py) unchanged, including the residual far category. No threshold tuning. Counts by final failure type follow. Block-only success above is evaluated over the trajectory.

|Planner|Pusher only|Wrong angle|Near miss|Pushed away|Barely moves|Stall|Far|
|---|---:|---:|---:|---:|---:|---:|---:|
|CEM|26|4|11|6|2|9|2|
|Rate matched|33|2|12|13|2|8|3|

Seed 42 against the [original labels](hand_labels_seed42.csv), one-based. Agreement 16/20 overall and 16/16 for shared failures under the existing many-to-one allowances. Four A labels became successes (14, 34, 80, 145). This compares reruns, not identical trajectories.

|Hand|State|Episodes|
|---|---|---|
|A|pusher_only|6, 49, 82, 128, 147|
|A|near_miss|64, 75|
|F|pusher_only|67, 93|
|B|near_miss|92|
|B|wrong_angle|127|
|D|pushed_away|15, 70, 111|
|C|stall|112|
|G|barely_moves|55|
