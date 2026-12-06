# Residual SAC, task 6 at `n_action_steps` 10: run `nas10_run1` (Kaggle, 2026-12-05/06)

The first run with the fix of `7ffa999` and the session-resume fix of `094e66b`, under the hypothesis stated
in `rl_based_tuning/README.md` (stated 2026-12-04, amended 2026-12-05, both before training). Stage `"train"` of
`rl_based_tuning/kaggle_sac_residual.ipynb` as committed in `fdaa3ee`, run through the Kaggle API as the private
kernel `swagatk/sac-residual-nas10-run1`, version 1 (2 x Tesla T4; `kernel-metadata.json`,
`train/kaggle_kernel_v1.log`). Held-out evaluation (H1) is stage `"eval"`, version 2 of the same kernel
(`eval/`, below).

**Outcome: negative.** H2 fails for two of three seeds, and the held-out evaluation shows no gain: the
residual 47/90 against the base 51/90 on the same episodes (exact McNemar p = 0.60).

## Setup

- Three training runs at once (seeds 0, 1, 2; seeds 0 and 2 shared GPU 0), 100 episodes each, task 6, base
  `lerobot/smolvla_libero@a24f1f3804`, `n_action_steps` 10, 520 steps per episode.
- Training init states 10-49, soft resets; 5 warm-up episodes that update only the critic and execute the
  untrained head's exploration noise; residual cap 0.15 std per dimension; preflight check off. Every other flag
  is at its default (full list in `train/provenance_seed<s>.jsonl`).
- Code at `094e66b`, clean tree (`git_dirty: false`) in all three provenance records; lerobot `b6ec006`, torch
  2.11.0, MuJoCo 3.13.0, robosuite 1.4.1. Notebook settings of the session: `train/notebook_settings.jsonl`.
- All three runs finished in the one session with exit code 0 (started 19:43; seed 1 finished at 22:15,
  seed 2 at 23:57, seed 0 at 00:01, Kaggle clock). No traceback in `train/logs/`.

## Checks before reading

- Each checkpoint (in the archive, below) has episode index 99 and a success history of 100 entries; the
  counts below were recomputed locally from those checkpoints and match `train/h2_training_success.txt` and
  the per-episode lines in `train/logs/`.
- Training episodes use their own episode seeds (`1_000_000 + 10_000 x seed + episode`) and init states
  10-49; evaluation uses init states 0-9 (`train_init_states` / `eval_init_states` in the provenance).

## Results

Successes per training episode, from each checkpoint's `success_history`. The base alone on the same
training init states, soft reset as in training, without noise: 21/40 (52.5%,
`week6/sac_residual_base_nas10/`).

| Seed | Warm-up (eps 1-5) | Eps 1-20 | 21-40 | 41-60 | 61-80 | 81-100 | Eps 6-100 | One-sided Fisher p vs 21/40 | H2 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 3/5 | 5 | 7 | 5 | 8 | 8 | 30/95 (31.6%) | 0.0187 | fails |
| 1 | 2/5 | 10 | 9 | 12 | 5 | 9 | 43/95 (45.3%) | 0.2807 | holds |
| 2 | 2/5 | 4 | 12 | 7 | 4 | 8 | 33/95 (34.7%) | 0.0423 | fails |

H2 (`rl_based_tuning/README.md`): training success over episodes 6-100 not below the base's 21/40, Fisher
exact p >= 0.05 for a deficit, per seed. It fails for seeds 0 and 2 and holds for seed 1
(`train/h2_training_success.txt`, computed by the notebook).

Mean |delta| per action dimension, as a fraction of the per-dimension cap (the head's tanh output; 1 is the
cap), from the `[train]` log lines:

| Seed | Episode 1 (warm-up) | Mean over eps 6-20 | Mean over eps 81-100 |
|---|---|---|---|
| 0 | 0.27-0.30 | 0.48-0.69 | 0.39-0.57 |
| 1 | 0.24-0.28 | 0.34-0.53 | 0.52-0.65 |
| 2 | 0.26-0.30 | 0.58-0.73 | 0.38-0.57 |

## Reading of the training results

- By the reading stated before the run, H2 failing is a negative result like pilots 1 and 2: in two of three
  seeds, training success after the warm-up is below the base alone on the same init states. Unlike pilot 1,
  no seed declines across training (each seed's last 20 episodes are at or above its episodes 6-25), and
  none climbs above the base either.
- Caveat on H2: training episodes execute the stochastic head (sampled delta, here about half the cap on
  average), while the base's 21/40 is the base without any noise. H2 therefore does not separate "the learned
  residual hurts" from "the exploration noise at this size hurts". Pilot 1's diagnostic found the untrained
  head's noise harmless at `n_action_steps` 1; at 10, and at the larger |delta| the trained head samples, it was
  not measured. The held-out evaluation runs the residual deterministically and is the measure of the residual
  itself (H1); it is reported either way.
- No hyperparameter is changed on the strength of these numbers before H1 is read; any change after this run is
  chosen on training init states and re-tested on new evaluation seeds (`rl_based_tuning/README.md`).

## Held-out evaluation (H1)

Stage `"eval"` of the notebook at `0d1ed52` (the same notebook as `fdaa3ee` with `STAGE = "eval"`), kernel
version 2, 2026-12-06 (`eval/kaggle_kernel_v2.log`, `eval/kernel-metadata_v2.json`), inputs: the output of
version 1 (the training run) and of `swagatk/sac-residual-base-nas10` (the base episodes on seeds 0-2). Code at
`094e66b`; the full test suite ran in the session (1193 passed, 1 skipped).

Each training seed's final checkpoint (episode index 99) against the base on held-out init states 0-9, each
training seed on its own evaluation seeds, base and residual on the same episodes; the residual is
deterministic (tanh of the mean), hard resets.

Checks before reading: `tools/validate_run.py` passes on each of the nine `eval/seed_<s>/seed<e>/` folders (task 6,
its seed, init states 0-9 once each for both policies, `n_action_steps` 10, one commit `094e66b`, clean tree). The
checkpoints the evaluation loaded are byte-identical to version 1's (sha256), and every evaluation provenance
record names the checkpoint of its own training seed at episode 99. The base files of seeds 0-2 are byte-identical
to `week6/sac_residual_base_nas10/eval_base_nas10/` (run at `7ffa999`, whose evaluation path `094e66b` does not
change); seeds 3-8 ran base and residual in this session. Every job exited with code 0 and the job logs hold no
traceback; the one in the kernel log is MuJoCo's EGL context destructor from the notebook's EGL check, as in
version 1. The counts and tests below were recomputed locally from the CSVs and match the notebook's reports.

| Training seed | Evaluation seeds | Base | Residual | Only base / only residual | Exact McNemar p | 95% interval, residual - base |
|---|---|---|---|---|---|---|
| 0 | 0, 1, 2 | 16/30 | 11/30 | 9 / 4 | 0.27 | -35.5 to +9.9 points |
| 1 | 3, 4, 5 | 16/30 | 16/30 | 3 / 3 | 1.00 | -15.3 to +15.3 points |
| 2 | 6, 7, 8 | 19/30 | 20/30 | 6 / 7 | 1.00 | -21.6 to +26.7 points |
| Pooled (90 distinct episodes) | 0-8 | 51/90 (56.7%) | 47/90 (52.2%) | 18 / 14 | 0.60 | -16.8 to +8.8 points |

Intervals: exact, conditional on the number of discordant episodes (Clopper-Pearson on the share won by the
residual; `paired_difference_ci` in `noise_reachability/compare_action_steps.py`). Per-seed and pooled reports:
`eval/seed_<s>/comparison_base_vs_residual.txt`, `eval/comparison_pooled.txt`.

H1 (at least 10 more successes than the base over the 90 pairs, ahead for each training seed, McNemar p < 0.05)
is not met: the residual has 4 fewer successes, is behind for seed 0, level for seed 1 and one ahead for seed 2.
It is not behind with p < 0.05 either.

## Overall reading

- By the rule stated before the run, H2 failing makes this a negative result, like pilots 1 and 2; H1 shows no
  gain. The residual trained for 100 episodes does not raise task 6 above the base. The interval excludes the
  gain H1 asked for (+11 points) but not a small one (up to +8.8 points), and not a loss of up to 16.8 points.
- Unlike pilot 2 (held-out 15/30 to 3/30 and 6/30), the deterministic residual does not damage the base on
  held-out episodes. Seeds 0 and 2, whose training success fell below the base, are -5 and +1 here; this is
  consistent with the caveat that the training deficit came partly from exploration noise, but these runs do not
  test it.
- Not recorded: the eval session's line in `notebook_settings.jsonl`. The notebook appends it before copying the
  previous output over the output folder, which overwrites the file; the session's commit and settings are in its
  kernel log and the evaluation provenance records. Fixed in the notebook after this run (the line is now appended after the copy).

## Files

- `train/h2_training_success.txt`: H2 per seed, as the notebook wrote it.
- `train/logs/train_nas10_run1_seed<s>.log`: per-episode training lines (success, steps, mean of the last 20,
  mean |delta| per dimension).
- `train/provenance_seed<s>.jsonl`: commit, dirty state, packages, GPU and every flag of each training run.
- `train/notebook_settings.jsonl`, `train/kaggle_kernel_v1.log`, `kernel-metadata.json`: the training session.
- `eval/seed_<s>/seed<e>/`: per-episode CSVs for base and residual, provenance and the comparison of each
  evaluation seed; `eval/seed_<s>/per_episode_*.csv` and `comparison_base_vs_residual.txt`: the training seed's
  three evaluation seeds merged; `eval/comparison_pooled.txt`; `eval/logs/`: the evaluation job logs.
- Not committed (6.1 GB: checkpoints, replay buffers, offline W&B runs): the full output of version 1 is
  archived locally in `~/archive/efficient_vla/sac-residual-nas10-run1-v1/` (checksums verified) and remains
  the output of kernel version 1 on Kaggle. The evaluation files and version 2's results zip are archived in
  `~/archive/efficient_vla/sac-residual-nas10-run1-v2-eval/` (checksums in `SHA256SUMS`); version 2's copies of
  the checkpoints are identical to version 1's and are not archived again.
