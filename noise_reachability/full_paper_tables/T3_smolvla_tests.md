| Experiment | States | `sampled` | `full` | `repeat` | p (one-sided) |
| --- | --- | --- | --- | --- | --- |
| Search, task 0 | 0/2, 0/5, 0/6, 0/7, 0/8 | 0/350 (0.0-1.0%) | 5/350 (0.5-3.3%) | 20/350 (3.5-8.7%) | no test |
| First test | 4/2, 6/8, 8/4 | 10/210 (2.3-8.6%) | 17/210 (4.8-12.6%) | 16/210 (4.4-12.1%) | 0.16 |
| Second test, 1 | 6/8 | 2/300 (0.1-2.4%) | not run | 10/300 (1.6-6.0%) | 0.018 |
| Second test, 2 | 0/11, 4/11, 6/12, 7/33 | 1/600 (0.0-0.9%) | not run | 38/600 (4.5-8.6%) | 4.1e-11 |
| Replication, A | 0/14, 0/27, 4/18, 4/26, 6/14, 6/20, 7/38, 7/47 | 3/400 (0.2-2.2%) | not run | 23/400 (3.7-8.5%) | 3.4e-05 |
| Replication, B | 0/14, 0/27, 4/18, 4/26, 6/14, 6/20 | 2/300 (0.1-2.4%) | not run | 10/300 (1.6-6.0%) | 0.018 |
| Unsearched states | 0/33, 0/35, 0/39, 0/42, 0/49 | 0/200 (0.0-1.8%) | not run | 13/200 (3.5-10.9%) | 9.2e-05 |

Pooled successes with exact 95% intervals. p: Fisher's exact test (last row: exact test stratified by state), `repeat` above `sampled`, fixed before the runs. The two tests of the second experiment, and tests A and B, are each Holm-corrected at 0.05, and all four pass; test B is test A without task 7, so the two are not independent. States of the search and of the first test were selected for failing 16 sampled draws, the others for failing 32; 48 further draws on the first test's states gave 1 success, on 8/4. No draw from before a test is counted here.
