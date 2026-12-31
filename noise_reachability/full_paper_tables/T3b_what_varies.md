| Run | Perturbation at each inference | Draws per state | Successes (exact 95%) |
| --- | --- | --- | --- |
| 1 | noise: constant (`repeat`) | 100 | 50/800 (4.7-8.2%) |
| 1 | noise: drifting, correlation 0.9 | 100 | 42/800 (3.8-7.0%) |
| 1 | noise: redrawn, half temperature | 100 | 1/800 (0.0-0.7%) |
| 1, subset | noise: constant (`repeat`) | 20 | 9/160 (2.6-10.4%) |
| 1, subset | noise: drifting, correlation 0.9 | 20 | 7/160 (1.8-8.8%) |
| 1, subset | noise: drifting, correlation 0.5 | 20 | 9/160 (2.6-10.4%) |
| 1, subset | noise: redrawn, `repeat` form | 20 | 1/160 (0.0-3.4%) |
| 1, subset | noise: redrawn (`sampled`) | 20 | 1/160 (0.0-3.4%) |
| 2 | arm offset: constant | 100 | 55/800 (5.2-8.9%) |
| 2 | arm offset: constant, twice the size | 100 | 35/800 (3.1-6.0%) |
| 3 | arm offset: constant | 50 | 25/400 (4.1-9.1%) |
| 3 | arm offset: drifting, correlation 0.5 | 50 | 33/400 (5.7-11.4%) |
| 3 | arm offset: redrawn | 50 | 19/400 (2.9-7.3%) |

States 0/6, 0/8, 4/11, 4/26, 6/8, 6/12, 7/33, 7/47. The subset is the 20 of run 1's 100 draws per state on which all its conditions ran. Offsets are added to the arm actions under `sampled` noise.
