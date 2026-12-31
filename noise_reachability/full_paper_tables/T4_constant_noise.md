| VLA | Task/state | `sampled` | `repeat` | p (one-sided) |
| --- | --- | --- | --- | --- |
| SmolVLA | 0/0 | 0/40 | 6/40 |  |
| SmolVLA | 1/16 | 0/40 | 11/40 |  |
| SmolVLA | 4/11 | 0/40 | 3/40 |  |
| SmolVLA | 5/20 | 0/40 | 1/40 |  |
| SmolVLA | 6/8 | 0/40 | 0/40 |  |
| SmolVLA | 7/12 | 0/40 | 8/40 |  |
| SmolVLA | 8/2 | 3/40 | 5/40 |  |
| SmolVLA | 0/2 | 0/40 | 2/40 |  |
| SmolVLA | all 8 | 3/320 (0.2-2.7%) | 36/320 (8.0-15.2%) | 4.9e-09 |
| pi0 | 0/28 | 3/40 | 0/40 |  |
| pi0 | 6/11 | 5/40 | 0/40 |  |
| pi0 | 6/14 | 0/40 | 0/40 |  |
| pi0 | 6/20 | 1/40 | 0/40 |  |
| pi0 | 6/27 | 1/40 | 0/40 |  |
| pi0 | all 5 | 10/200 (2.4-9.0%) | 0/200 (0.0-1.8%) | 1 |
| X-VLA | 1/18 | 3/40 | 7/40 |  |
| X-VLA | 6/14 | 0/40 | 0/40 |  |
| X-VLA | 9/13 | 0/40 | 0/40 |  |
| X-VLA | 1/49 | 1/40 | 1/40 |  |
| X-VLA | 6/20 | 0/40 | 0/40 |  |
| X-VLA | all 5 | 4/200 (0.5-5.0%) | 8/200 (1.7-7.7%) | 0.18 |

States at 0 of 32 sampled draws; new seeds. `sampled`: new noise at every chunk; `repeat`: one random noise vector per episode, the same at every action step and chunk. Pooled rows: exact 95% interval; p: exact test stratified by state, `repeat` above `sampled`, fixed before the runs; it does not test the reverse, which pi0's counts suggest. Other steps had searched all SmolVLA states here but 1/16, 5/20, 8/2; on these three (post hoc): `sampled` 3/120, `repeat` 17/120. X-VLA's 1/49 comes from a screen of states 30-49, run to find more such states. pi0.5 had no state at 0 of 32.
