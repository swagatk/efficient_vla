| States | Task/state | Training | Episodes | Base | Noise | Own |
| --- | --- | --- | --- | --- | --- | --- |
| Trained | 0/2, 0/5, 0/6, 0/7, 0/8 | 30 | 80 | 0 | 31, 31, 37 | 1, 2, 3 |
| Trained | 0/11 | 7 | 16 | 0 | 3, 3, 6 | -- |
| Trained | 6/8, 6/12 | 33 | 64 | 1 | 14, 7, 14 | -- |
| Trained | 7/33 | 33 | 32 | 0 | 29, 30, 26 | -- |
| Held out | 0/14, 0/27 | 0 | 32 | 1 | 17, 14, 14 | -- |
| Held out | 6/14, 6/20 | 0 | 64 | 0 | 0, 0, 0 | -- |
| Held out | 7/38, 7/47 | 0 | 64 | 0 | 6, 0, 0 | -- |
| Other | 0/0 | 0 | 16 | 0 | 16, 16, 16 | 0, 0, 0 |
| Other | 0/1, 0/3, 0/4, 0/9 | 0 | 64 | 37 | 45, 44, 42 | 48, 38, 47 |
| Other | 6/0, 7/4 | 0 | 64 | 14 | 39, 38, 38 | -- |

Successes with `sampled` noise; one count per training seed. Noise: trained on constant-noise successes, Training of them on the row's states; Own: the same training on the base's own successes, run on task 0 only. Episodes: per policy. p, one-sided McNemar: Noise above base on the trained states 1.3e-23, 1.5e-20, 4.4e-24; Noise above Own on the first row 9.3e-10, 1.5e-08, 2.7e-09 per seed.
