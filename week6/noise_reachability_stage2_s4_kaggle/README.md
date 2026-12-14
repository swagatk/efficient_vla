# Stage 2 S4, Kaggle v2: do constant-offset successes distil as constant-noise successes do?

Protocol: `noise_reachability/README.md`, "Stage 2 S4" (written before any S4 episode). Kaggle notebook
`swagatk/stage2-s4-offset-distillation` (`noise_reachability/kaggle_stage2_s4_offset_distillation.ipynb` at d2d5834,
code at 527ba80), 2 x T4, two sessions: version 1 (2026-12-12/13, 11.0 h: replays, training, 313 evaluation episodes)
and version 2 (2026-12-13/14, 9.4 h: the other 1,479), which resumed from version 1's output.

**Result: test 1, the positive control and test 2 pass.** Reading as pre-registered: *offset successes distil better
than noise successes, for these six adapters.* **The "better" rests on one state, 6/8** (post hoc, below); on the other
seven states together the arms are level.

## Files

- `run/`: the notebook's output without job logs, adapter weights and recordings. `run/s4_report.txt` (+ `.json`) was
  written on Kaggle; running `analyze_stage2_s4.py` locally on the full output gives the identical text.
- `checks/check_s4.py` / `.txt`: an independent recount written without the analysis module, with the per-state and
  leave-one-state-out readings. It agrees on every count and p.

## Numbers (`run/s4_report.txt`, `checks/check_s4.txt`)

- Harness: 12 of 12 step-16 episodes reproduced in both sessions. Provenance: 274 records, one commit, clean trees.
- Replay: all 253 successes succeeded again (O 115, N 138); 108 matched per arm (gate: 40).
- Evaluation: 256 episodes per policy (8 trained states x seeds 16-47), sampled noise, no offset.

| policy | seed 0 | seed 1 | seed 2 | pooled |
|---|---|---|---|---|
| base | | | | 1/256 (0.4%) |
| O, offset successes | 119 | 113 | 120 | 352/768 (45.8%) |
| N, noise successes | 106 | 97 | 103 | 306/768 (39.8%) |

- Test 1 (O_i above base, one-sided McNemar): p < 1e-33 in each of the 3 seeds. Positive control (N_i above base): p < 1e-28
  in each.
- Test 2 (O against N, pooled): discordant 154/108, p 0.0053, O ahead in all 3 seed pairs; O - N 1.9 to 10.1 points
  (approximate 95%). Per seed p 0.208, 0.113, 0.075: no pair differs by itself. The pooled p and interval treat the 768
  pairs as independent, which they are not, so both are too narrow.

## Where O - N comes from (post hoc, not pre-registered)

Successes of 96 per arm (3 adapters x 32 seeds):

| state | 0/6 | 0/8 | 4/11 | 4/26 | 6/8 | 6/12 | 7/33 | 7/47 |
|---|---|---|---|---|---|---|---|---|
| O | 7 | 91 | 27 | 28 | 50 | 25 | 58 | 66 |
| N | 7 | 83 | 27 | 21 | 7 | 39 | 70 | 52 |
| O - N | 0 | 8 | 0 | 7 | 43 | -14 | -12 | 14 |

The whole difference is 46 episodes, 43 of them on 6/8. Without 6/8, O has 302 and N 299 of 672 (discordant 105/102,
p 0.89); leaving out any other single state keeps p below 0.05. N is ahead on 6/12 and 7/33. Why N learns 6/8 so much
less, from the same number of episodes (16 per arm), is not known.

## What it shows and what it does not

- **Distillation is not specific to constant noise.** Successes found with a constant action offset, trained into a
  LoRA, make the resistant states solvable with ordinary sampled noise and no offset, at about the rate noise successes
  do. N's 39.8% is close to step 10's 40.1% (231 of 576, on its own set of states and data size).
- **It does not show that offsets are the better teacher.** The pre-registered test passes for these six adapters, but
  through one state.
- Trained states only, with fresh noise on the same scenes; nothing is said about new scenes. No arm trained on ordinary
  successes, so O's gain is not shown to come from the offset itself.
