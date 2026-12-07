# LeWorldModel Push-T baseline

The released [Push-T checkpoint](https://huggingface.co/quentinll/lewm-pusht) ran on a Colab T4 GPU using the official LeWorldModel evaluator and its default CEM planner settings.

| Run | Seed | Successful attempts | Success rate | Evaluation time |
| --- | --- | --- | --- | --- |
| Smoke test | 42 | 5 / 5 | 100% | 15.7 s |
| Baseline | 42 | 48 / 50 | 96% | 180.7 s |

The evaluator sampled starting points from the published Push-T trajectories. It used a horizon of 5 action blocks, 5 actions per block, a goal offset of 25 steps, and a budget of 50 steps per attempt. Times exclude setup and data download. The causes of the two failed attempts remain open.
