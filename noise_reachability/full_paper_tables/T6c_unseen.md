| Task | States | Episodes | Base | Round 1 | Round 2 |
| --- | --- | --- | --- | --- | --- |
| 0 | 20 | 160 | 58 | 99, 99, 87 | 89, 94, 87 |
| 6 | 20 | 160 | 89 | 71, 85, 77 | 89, 96, 84 |
| 7 | 19 | 152 | 106 | 90, 102, 89 | 90, 102, 89 |
| all | 59 | 472 | 253 | 260, 286, 253 | 268, 292, 260 |

Successes with `sampled` noise; one count per training seed; Episodes: per policy. Initial states 30-49 without those in any training set. Against the base, all tasks, two-sided McNemar p: round 1 0.65, 0.017, 1; round 2 0.29, 0.0058, 0.65. On task 7 round 2 found no new success, so its adapters are round 1's.
