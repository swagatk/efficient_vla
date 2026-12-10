# Stage 2 S2: explorer yield on held-out resistant states (Kaggle 2xT4, 2026-12-10)

Protocol: `noise_reachability/README.md`, "Stage 2 S2", fixed before the run (`8b4e72a`). Notebook
`noise_reachability/kaggle_stage2_s2_explorer_yield.ipynb` at commit `8b4e72a` (pinned by `42af72e`), kernel
`swagatk/stage2-s2-explorer-yield` version 1, `lerobot/smolvla_libero` at `a24f1f3804`, `n_action_steps=10`, 520 steps,
lerobot 0.6.2, torch 2.11.0, mujoco 3.13.0, robosuite 1.4.1 (the package set of steps 18-20). One session,
2026-12-10 11:55 to 19:47 UTC between first and last provenance records (host `7de02fb2c41c`; 8.2 h of session time).
Source: `stage2_s2_results.zip`, sha256 `5003f80e25caa0e3ba7806d30d14154215990275527ec587c04a2ea9e87d97e2`, committed as
`run/` without logs (as steps 12-20). Zip, full kernel log and notebook archived locally in
`~/archive/efficient_vla/noise-reachability-stage2-s2-v1/`.

Files in `run/`: `task_<t>/screen{1,2}/state<s>/` (screen episodes), `task_0/scene/` (scene checks),
`task_0/<arm>/state<s>_block<b>/` (arm episodes), `harness/session0/`, `gate_second.json`, `gate_select.json`, the
notebook's `s2_report.txt` (+ `.json`) and `s2_table.csv`, and `repo_commit.txt`. `checks/check_s2_v1.py` is an
independent check written without `analyze_stage2_s2.py`; its output is `checks/check_s2_v1.txt`.

## Checks

- Wrapper checks (`check_step5a.py`) passed on tasks 0, 4, 6 and 7; the notebook's test suite passed on Kaggle.
- Harness: 12 of 12 of step 16's committed episodes reproduced exactly (at least 11 needed).
- Provenance: 191 records, all at `8b4e72a`, clean trees.
- `analyze_stage2_s2.py` re-run locally on `run/`: report identical to the notebook's.
- `checks/check_s2_v1.py`: the same counts per arm and state, every arm's ids as the protocol fixes them (fresh ids
  56000 + 100e + j; the ticket's within 10000-10049), every success shorter than 520 steps and every failure 520, each
  selected state at 0 of 32 in the screen, and T1's p recomputed by exact enumeration: 9.246e-05.

## Screen

Sampled noise, ids 50000 + 40i + j. Successes in the first part (8 per state): task 0 69/160, task 4 86/160, task 6
92/160, task 7 107/136. Nine states were at 0 of 8 and got 24 more: 4/31 (5 successes), 4/49 (5), 6/35 (3),
0/41 (4), and 0/33, 0/35, 0/39, 0/42, 0/49 (0). **Five states were eligible (0 of 32), all of task 0**; all five
passed the scene check and were selected (the rule needs at least 4).

## Result under the rule fixed in advance: T1 passes

| Arm (40 ids x 5 states) | 0/33 | 0/35 | 0/39 | 0/42 | 0/49 | Pooled | Exact 95% |
|---|---|---|---|---|---|---|---|
| `sampled` | 0 | 0 | 0 | 0 | 0 | 0/200 (0.0%) | 0.0-1.8% |
| `repeat` (fresh constant noise) | 5 | 0 | 2 | 1 | 5 | 13/200 (6.5%) | 3.5-10.9% |
| ticket (step 16's ranked ids) | 7 | 6 | 0 | 3 | 6 | 22/200 (11.0%) | 7.0-16.2% |
| offset (`sampled_offset1`) | 1 | 1 | 0 | 0 | 3 | 5/200 (2.5%) | 0.8-5.7% |

- **T1 (H-a): `repeat` above `sampled`, exact stratified one-sided p = 9.25e-05: passes.** Mantel-Haenszel odds ratio
  infinite (no `sampled` success). Coverage: `repeat` succeeded on 4 of 5 states, `sampled` on none. `repeat`'s 6.5%
  is close to the 5.5% the design expected from states 0-29.
- **H-b (interval reading, descriptive):** ticket / `repeat` rate ratio 0.82-3.66. The interval does not exclude 2, so
  the hypothesis "about as many, not twice" is not confirmed; it does not show the ticket above `repeat` either. The
  ticket ran the same 40 ids on all five states, which share a task, so its episodes are clustered and this interval
  is too narrow.
- **H-c (interval reading):** offset / `repeat` rate ratio 0.11-1.15. Twice `repeat` is excluded, but "keeps half" is
  not shown (lower end below 0.5): the hypothesis that the offset yields about as many as constant noise is not
  supported here; the point estimate is lower (5 against 13).
- First success (episode index within the 40, in the arm's order): `repeat` 2, -, 19, 31, 25; ticket 6, 3, -, 12, 2;
  offset 25, 1, -, -, 10.

## Scope

All five selected states are of task 0, so the result is about task 0. Tasks 4, 6 and 7 had no held-out state at 0 of
32: their resistant held-out states, when sampling found nothing in 8, found something in the next 24. The selection
on 0 of 32 favours `sampled` in the arms (regression to the mean), so it does not inflate T1.
