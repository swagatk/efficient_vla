| VLA | Checkpoint (revision) | Control | Success, 300 episodes (exact 95%) | Hand spread per axis, mm: median (range) | Persistent share |
| --- | --- | --- | --- | --- | --- |
| SmolVLA | `lerobot/smolvla_libero` (a24f1f3) | relative | 198/300 (60.3-71.3%) | 1.13 (0.53-2.75) | 0.73 |
| pi0 | `lerobot/pi0_libero_finetuned_v044` (45dcc8f) | relative | 147/300 (43.2-54.8%) | 6.78 (3.14-14.35) | 0.41 |
| pi0.5 | `lerobot/pi05_libero_finetuned_v044` (7152f13) | relative | 285/300 (91.9-97.2%) | 0.97 (0.36-1.88) | 0.56 |
| X-VLA | `lerobot/xvla-libero` (8e6aeef) | absolute | 270/300 (86.0-93.2%) | 0.033 (0.018-1.13) | 0.61 |

LIBERO-10, 10 actions executed per chunk. Success: one episode per initial state 0-29 of each task, the same (task, state, seed) for every VLA; one draw each, so not a seed variance. Hand spread: standard deviation (root mean square over x, y, z) of the measured hand position after one chunk, across 32 noises from the same simulator state; 30 observations per VLA. Persistent share: part of a noise's effect that is the same at every observation; 0.033 expected by chance.
