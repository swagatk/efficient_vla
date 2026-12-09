# Residual SAC, task 6 at `n_action_steps` 10: run `nas10_run2`, persistent exploration (Kaggle, 2026-12-07/08)

Run 2 of `rl_based_tuning/README.md` ("Run 2: persistent exploration", stated 2026-12-06 before any code). It is
the same as run 1 (`week6/sac_residual_task6_nas10_run1/`) except `--exploration_rho 1`: the head's exploration
uses one standard-normal draw per episode instead of a fresh draw at every step. Stage `"train"` of
`rl_based_tuning/kaggle_sac_residual.ipynb` as committed in `8380dc4`, run through the Kaggle API as the private
kernel `swagatk/sac-residual-nas10-run2`, version 1 (2 x Tesla T4; `kernel-metadata.json`,
`train/kaggle_kernel_v1.log`). The held-out evaluation (H1') is stage `"eval"`, version 2 of the same kernel
(`kernel-metadata_v2.json`; inputs: version 1 and `swagatk/sac-residual-nas10-run1`).

**Training outcome: H3 not met, H2' fails for seed 2.** Persistent exploration made no difference to training success
that could be detected: 109/285 against run 1's 106/285 on the same episodes (one-sided exact McNemar p = 0.43).

**Held-out outcome: H1' not met; the run-2 residual is worse than the base.** 28/90 against the base's 55/90 on the
same 90 held-out episodes (34 / 7 discordant, exact McNemar p = 2.5e-5), and worse than run 1's residuals on the
same episodes (49/90, p = 0.003).

## Setup

- Three training runs at once (seeds 0, 1, 2), 100 episodes each, task 6, base `lerobot/smolvla_libero`,
  `n_action_steps` 10, 520 steps per episode, training init states 10-49, soft resets, 5 warm-up episodes,
  preflight off, `--exploration_rho 1`; every other flag at run 1's value (full list in
  `train/provenance_seed<s>.jsonl`).
- Code at `96addf7`, clean tree (`git_dirty: false`) in all three provenance records; lerobot `b6ec006`, torch
  2.11.0, MuJoCo 3.13.0, robosuite 1.4.1. The session ran the full test suite first (1203 passed, 1 skipped).
  Notebook settings of the session: `train/notebook_settings.jsonl`.
- All three runs finished in the one session with exit code 0 (started 22:29; seed 1 finished at 00:56, seed 0
  at 02:26, seed 2 at 02:38, Kaggle clock). The one traceback in the kernel log is MuJoCo's EGL context
  destructor in the notebook's EGL check before the tests, as in run 1; the training logs hold none.

## Checks before reading

- Each checkpoint (in the archive, below) has episode index 99 and a success history of 100 entries equal to
  the per-episode lines in `train/logs/`.
- Every episode 1-100 of each seed started from the same init state as the same episode of run 1
  (`week6/sac_residual_task6_nas10_run1/train/logs/`), so the H3 pairing is valid.
- H2' and H3 were recomputed locally from the checkpoints and logs and match `train/h2_training_success.txt` and
  `train/h3_training_vs_nas10_run1.txt`, as the notebook wrote them.

## Results

Successes per training episode, from each checkpoint's `success_history`. The base alone on the same training init
states, soft reset, no noise: 21/40 (52.5%, `week6/sac_residual_base_nas10/`).

| Seed | Warm-up (eps 1-5) | Eps 1-20 | 21-40 | 41-60 | 61-80 | 81-100 | Eps 6-100 | Run 1, eps 6-100 | One-sided Fisher p vs 21/40 | H2' |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2/5 | 10 | 9 | 4 | 10 | 7 | 38/95 (40.0%) | 30/95 | 0.1258 | holds |
| 1 | 3/5 | 9 | 10 | 9 | 10 | 5 | 40/95 (42.1%) | 43/95 | 0.1791 | holds |
| 2 | 1/5 | 4 | 4 | 9 | 8 | 7 | 31/95 (32.6%) | 33/95 | 0.0249 | fails |

H3 (primary): pooled over the three seeds, episodes 6-100, 285 pairs with run 1: run 2 109, run 1 106; 62 episodes
succeeded only in run 2 and 59 only in run 1; one-sided exact McNemar p = 0.43, so H3 is not met.

Mean |delta| per action dimension, as a fraction of the per-dimension cap, from the `[train]` log lines (ranges over
the 7 dimensions):

| Seed | Episode 1 (warm-up) | Mean over eps 6-20 | Mean over eps 81-100 |
|---|---|---|---|
| 0 | 0.07-0.50 | 0.32-0.52 | 0.40-0.67 |
| 1 | 0.02-0.46 | 0.44-0.60 | 0.51-0.67 |
| 2 | 0.03-0.43 | 0.35-0.60 | 0.52-0.62 |

In episode 1 the spread across dimensions is wider than run 1's (0.24-0.30) because one draw per episode is not
averaged over steps; later the sizes are in run 1's range.

## Reading of the training results

- By the reading stated before the run: no effect of persistent exploration on training success is shown at this
  budget, and option 2 (replay seeded with successes found by persistent noise) is next. The difference from
  run 1 is +3 successes in 285 pairs. Seed 0 is +8 and seeds 1 and 2 are -3 and -2.
- H2' fails for seed 2 only (run 1: seeds 0 and 2). As in run 1, training episodes execute the stochastic head, so
  H2' does not separate the learned residual from the exploration.
- Caveat on H3 (stated before the run): episodes within one training run share the learner and are not
  independent; the test treats them as independent pairs.
- No hyperparameter is changed on the strength of these numbers; H1' is read from the evaluation stage either way.

## Held-out evaluation (H1')

Each training seed's final checkpoint (episode index 99) against the base on held-out init states 0-9, training
seed 0 on evaluation seeds 9-11, seed 1 on 12-14, seed 2 on 15-17 (90 episodes not used in any earlier run); the
residual is deterministic (tanh of the mean), hard resets. Run 1's three final checkpoints were evaluated on the
same 90 episodes in the same session (reported, not tested, as registered). The base ran in this session too.

Checks before reading: `tools/validate_run.py` passes on all 18 evaluation folders (`eval/seed_<s>/seed<e>/` and
`eval/seed_<s>_nas10_run1/seed<e>/`: task 6, its evaluation seed, init states 0-9 once each, one commit `96addf7`,
clean tree). Every provenance record names the checkpoint of its own run and training seed, with
`n_action_steps` 10. The six checkpoints the session loaded are byte-identical (sha256) to those archived from run 1
version 1 and run 2 version 1. The job logs hold no traceback; the one in the kernel log is MuJoCo's EGL context
destructor from the notebook's EGL check, as before. The counts, tests and intervals below were recomputed locally
from the CSVs and match the notebook's reports. The session's settings line: `eval/notebook_settings_eval.jsonl`.

| Training seed | Evaluation seeds | Base | Run 2 residual | Only base / only run 2 | Exact McNemar p | 95% interval, run 2 - base | Run 1 residual (same episodes) |
|---|---|---|---|---|---|---|---|
| 0 | 9, 10, 11 | 18/30 | 14/30 | 8 / 4 | 0.39 | -32.1 to +12.1 points | 14/30 |
| 1 | 12, 13, 14 | 19/30 | 6/30 | 13 / 0 | 0.00024 | -43.3 to -21.9 points | 13/30 |
| 2 | 15, 16, 17 | 18/30 | 8/30 | 13 / 3 | 0.021 | -49.0 to -4.6 points | 22/30 |
| Pooled (90 distinct episodes) | 9-17 | 55/90 (61.1%) | 28/90 (31.1%) | 34 / 7 | 2.5e-5 | -39.0 to -16.3 points | 49/90 (54.4%) |

Reported, not tested: run 1 against the base on these episodes, 49 vs 55 (17 / 23 discordant, p = 0.43, -20.4 to
+8.1 points; per seed 14, 13, 22 vs 18, 19, 18); run 2 against run 1, 28 vs 49 (13 / 34 discordant, p = 0.0031,
-35.9 to -7.7 points). Intervals as in run 1 (exact, conditional on the discordant count;
`paired_difference_ci` in `noise_reachability/compare_action_steps.py`). Reports:
`eval/seed_<s>/comparison_base_vs_residual.txt`, `eval/seed_<s>_nas10_run1/comparison_nas10_run1.txt`,
`eval/comparison_pooled.txt`, `eval/comparison_pooled_vs_nas10_run1.txt`.

H1' (at least 10 more successes than the base, ahead for each seed, p < 0.05) is not met: run 2 has 27 fewer
successes, is behind for every seed, and is behind with p < 0.05 pooled and for seeds 1 and 2.

Not available: the per-dimension mean |delta| on the held-out episodes, which the run's registration listed as
reported. The evaluation path does not log it; only the training values above exist.

## Overall reading

- Run 2 is a negative result on all three registered tests. Persistent exploration (`rho` 1) did not change
  training success (H3) and its deterministic residual damages the base on held-out episodes (H1'), as pilot 2's
  did, while run 1's residuals, evaluated on the same episodes in the same session, do not (49/90 vs 55/90).
- The damage comes from the deterministic policy, not from the evaluation path: the same session reproduces run 1
  near its earlier level (49/90 here, 47/90 on evaluation seeds 0-8), and run 2's training success (109/285 with
  exploration on) was level with run 1's.
- Not tested, one candidate explanation: with one exploration draw per episode, the replay holds whole episodes
  displaced in one direction, and the actor's mean (what evaluation executes) is fitted to the critic on that data
  without being executed itself during training. The training |delta| sizes do not separate run 1 and run 2.
- By the reading stated before the run, option 2 (replay seeded with successes found by persistent noise) is next.

## Files

- `train/h2_training_success.txt`, `train/h3_training_vs_nas10_run1.txt`: H2' per seed and H3, as the notebook
  wrote them.
- `train/logs/train_nas10_run2_seed<s>.log`: per-episode training lines (init state, success, steps, mean of the
  last 20, mean |delta| per dimension).
- `train/provenance_seed<s>.jsonl`: commit, dirty state, packages, GPU and every flag of each training run.
- `train/notebook_settings.jsonl`, `train/kaggle_kernel_v1.log`, `kernel-metadata.json`: the training session;
  `kernel-metadata_v2.json`: the evaluation push.
- `eval/seed_<s>/seed<e>/`: per-episode CSVs for base and run-2 residual, provenance and the comparison of each
  evaluation seed; `eval/seed_<s>/`: the training seed's three evaluation seeds merged;
  `eval/seed_<s>_nas10_run1/`: the same for run 1's checkpoint of that seed; `eval/comparison_pooled*.txt`;
  `eval/logs/`: the evaluation job logs; `eval/kaggle_kernel_v2.log`, `eval/notebook_settings_eval.jsonl`: the
  evaluation session.
- Not committed (6.1 GB: checkpoints, replay buffers, offline W&B runs): the full output of version 1 is archived
  locally in `~/archive/efficient_vla/sac-residual-nas10-run2-v1/` (checksums in `SHA256SUMS`, verified) and
  remains the output of kernel version 1 on Kaggle. Version 2's evaluation files and results zip are archived in
  `~/archive/efficient_vla/sac-residual-nas10-run2-v2-eval/` (checksums in `SHA256SUMS`, verified); its copies of
  the checkpoints are identical to the version-1 archives and are not archived again.
