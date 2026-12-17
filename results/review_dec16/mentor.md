Hi Sir,

I timed 300 steps on an NVIDIA L4. At 100% and 25% respectively, the measured step times imply S1 253/99 seconds, S2 227/106 and S3 235/122, excluding setup. The current projection including the S1 control is 449.4 GPU hours before evaluation. Data loading took 54–84% of full-data step time.

Push-T has 18,685 episodes in this file. With 1,868 held out for both fractions, 25% of 16,817 gives 4,204 episodes (seed 2026). Both fractions use 139,380 steps. Can we keep 4,204? Exactly 5,000 would be 29.7% of training data.

On identical starts for seeds 42/43/44, released CEM got 134/127/129 and rate-matched CEM got 130/128/119 out of 150 each. The rerun differs from my earlier 130/127/133 but has the same mean. Rate matching gained 21 successes and lost 34, reducing success from 86.7% to 83.8%. Block-only successes were 424 and 426 out of 450.

I froze the original rules from 91fdec0 without tuning. Of 20 seed-42 hand labels, 16 remained failures and all 16 agreed under the existing mapping (A allows near miss or pusher only, B allows wrong angle or near miss, C allows stall or far). Episode 92 was B and classified near miss. Episodes 14, 34, 80 and 145 changed from A to success. The rules retain a residual far category.

Afras