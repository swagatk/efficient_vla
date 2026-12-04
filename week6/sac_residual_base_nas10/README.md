# Residual SAC: the base policy alone on task 6 at `n_action_steps` 10 (Kaggle, 2026-12-04)

Stage `"base"` of `rl_based_tuning/kaggle_sac_residual.ipynb`, run through the Kaggle API as the private kernel
`swagatk/sac-residual-base-nas10` (version 1, 2 x Tesla T4; `kernel-metadata.json`, `kaggle_kernel.log`). Code at
`7ffa999` (the residual SAC fix), clean tree in every `provenance.jsonl`; base `lerobot/smolvla_libero@a24f1f3804`,
`n_action_steps` 10, 520 steps. The notebook that ran is `5f633ea`'s plus the GPU-index fix committed with this
folder. Jobs ran from 20:56 to 21:19 (Kaggle clock), about 30 minutes of the session in all.

Purpose (`rl_based_tuning/README.md`, Status): before a residual run at `n_action_steps` 10, measure the base at
that setting through the RL code, on the held-out episodes the residual will be compared on and on the training
init states it trains on.

Checks before reading: `tools/validate_run.py` passes on each `eval_base_nas10/seed<s>/` (task 6, its seed,
init states 0-9 once each, `n_action_steps` 10, one commit, clean tree). The diagnostic's file name is not one the
validator reads; checked by hand: 40 rows, init states 10-49 once each, seed 0, task 6, same commit, clean tree,
`n_action_steps` 10, soft reset. No traceback in the job logs; the one in `kaggle_kernel.log` is MuJoCo's EGL
context destructor at the exit of the notebook's EGL sanity check, before any job started.

## Results

| | Episodes | Successes |
|---|---|---|
| Held-out, RL evaluation path (init states 0-9 x seeds 0, 1, 2) | 30 | 16 (seeds 7 / 5 / 4) |
| Same episodes, lerobot-eval (`week6/noise_reachability_step0_kaggle/nas10_all_tasks/`) | 30 | 20 |
| Training init states 10-49, soft reset as in training, seed 0 | 40 | 21 |

Harness check (`eval_base_nas10/harness_check.txt`): 8 episodes succeed only through lerobot-eval, 4 only through
the RL path, exact McNemar p = 0.39; init state 3 solved only by lerobot-eval, init state 1 only by the RL path
(permutation p = 0.08). The notebook's criterion (close counts, p > 0.05) is met on the p-value.

## Reading

- No evidence that the RL evaluation path differs from lerobot-eval at `n_action_steps` 10, but 30 episodes
  cannot rule out a gap of the size seen (4 episodes, 13 points). The two paths do not share episode noise:
  at `n_action_steps` 1 the same check gave 14 and 15 with 9 discordant episodes
  (`week6/sac_residual_task6_pilot1/harness_check.txt`), here 12. Residual and base are compared on the same
  episodes through the same path, so an offset between paths does not bias that comparison.
- The base succeeds on 21/40 training init states at 10, against the pilots' 16/40 at 1 (LIBERO-CTRL, quoted in
  `kaggle_sac_residual.ipynb`); training starts from about half successes.
