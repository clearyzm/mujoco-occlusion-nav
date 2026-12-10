# Route A Multi-Seed Benchmark (3 Training Seeds x 50 Paired Eval Seeds = 150 Rollouts/Method)

## Table A: Mean ± Std Across 3 Independent Training Seeds

| Metric | Unconstrained PPO | Safe+Slosh (No Mem) | Frame-Stack (4-Frm) | Ours (Occ-Mem) | p (Ours vs No-Mem) | p (Ours vs Frame-Stack) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Success Rate (%) | 92.67 ± 1.15 | 89.33 ± 11.55 | 93.33 ± 4.62 | 91.33 ± 5.03 | 0.624 | 0.551 |
| Collision Rate (%) | 7.33 ± 1.15 | 10.67 ± 11.55 | 6.67 ± 4.62 | 8.67 ± 5.03 | 0.624 | 0.551 |
| Min Ped Clearance (m) | 0.73 ± 0.04 | 0.96 ± 0.06 | 0.88 ± 0.03 | 0.96 ± 0.03 | 0.479 | < 0.001 |
| Peak Liquid Slosh (deg) | 41.37 ± 1.42 | 19.57 ± 0.71 | 21.64 ± 4.50 | 18.73 ± 2.79 | 0.054 | < 0.001 |
| Spill Violation >18deg (%) | 100.00 ± 0.00 | 50.67 ± 16.17 | 60.67 ± 31.26 | 45.33 ± 30.02 | 0.370 | < 0.001 |
| Waiting Time (s) | 0.57 ± 0.15 | 0.93 ± 0.06 | 0.67 ± 0.16 | 0.90 ± 0.09 | 0.110 | < 0.001 |
| Travel Time (s) | 4.68 ± 0.11 | 4.81 ± 0.23 | 4.92 ± 0.19 | 4.83 ± 0.04 | 0.766 | 0.111 |
