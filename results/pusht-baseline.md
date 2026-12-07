# LeWorldModel Push-T baseline

The released [Push-T checkpoint](https://huggingface.co/quentinll/lewm-pusht) ran on a Colab T4 GPU using the official LeWorldModel evaluator and its default CEM planner settings.

| Run | Seed | Successful attempts | Success rate | Evaluation time |
| --- | --- | --- | --- | --- |
| Smoke test | 42 | 5 / 5 | 100% | 15.7 s |
| 50-attempt baseline | 42 | 48 / 50 | 96% | 180.7 s |
| 150-attempt baseline | 42 | 130 / 150 | 86.7% | 557.0 s |

The evaluator sampled starting points from the published Push-T trajectories. It used a horizon of 5 action blocks, 5 actions per block, a goal offset of 25 steps, and a budget of 50 steps per attempt. Times exclude setup and data download. The 150-attempt run sampled its own starting points with seed 42.

For the 150-attempt run, the upstream [LeWorldModel commit](https://github.com/lucas-maes/le-wm/commit/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac) was `8edfeb336732b5f3ce7b8b210d0ba370a09e2cac`, with `stable-worldmodel==0.1.1`.

The 20 failed start rows in `pusht_expert_train.h5` were `136603`, `216272`, `221561`, `561391`, `867775`, `1020284`, `1074827`, `1099973`, `1113772`, `1237162`, `1301347`, `1322804`, `1504871`, `1528984`, `1772490`, `1775605`, `1917459`, `1920042`, `2194340`, `2263175`. The run records the outcomes and leaves the causes of failure open.
