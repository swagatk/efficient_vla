| Task/state | Training | Base | Offset | sum | Noise | sum |
| --- | --- | --- | --- | --- | --- | --- |
| 0/6 | 22 | 0 | 2, 2, 3 | 7 | 3, 2, 2 | 7 |
| 0/8 | 14 | 0 | 29, 30, 32 | 91 | 28, 27, 28 | 83 |
| 4/11 | 8 | 0 | 13, 4, 10 | 27 | 10, 9, 8 | 27 |
| 4/26 | 7 | 0 | 10, 8, 10 | 28 | 7, 9, 5 | 21 |
| 6/8 | 16 | 0 | 17, 19, 14 | 50 | 2, 1, 4 | 7 |
| 6/12 | 12 | 1 | 6, 11, 8 | 25 | 12, 13, 14 | 39 |
| 7/33 | 19 | 0 | 19, 18, 21 | 58 | 25, 21, 24 | 70 |
| 7/47 | 10 | 0 | 23, 21, 22 | 66 | 19, 15, 18 | 52 |
| all | 108 | 1 | 119, 113, 120 | 352 | 106, 97, 103 | 306 |

Successes with `sampled` noise and no offset, of 32 episodes per state and policy; one count per training seed, and their sum. Training: successful episodes per state in each training set. Offset against Noise, seeds pooled: two-sided McNemar p 0.0053, which treats the 768 pairs as independent although the seeds share their episodes.
