# Residual SAC fix of 2026-12-04: checks before any training run

The fix is described in `rl_based_tuning/README.md` (Status, 2026-12-04): the chunk position as a head input
(checkpoint format v3), `--n_action_steps` 10 by default, the noisy warm-up (`--warmup_exploration 1`), transition
assembly out of `train()`, and provenance from `evaluate()` and `diagnose()`. Every check ran on the uncommitted
tree on top of `014bce4`, the code that is committed with this folder.

**Gate 3: real model, real entry point (local RTX 4090 Laptop, 2026-12-04).**

- `check_zero_residual.json` / `.log` (`rl_based_tuning/check_zero_residual.py`, task 6, init state 0, seed 0,
  60 steps): ALL OK. A freshly initialised head, deterministic, executes the base policy's actions bit for bit
  (max difference 0.0) after the clip to the action bounds that robosuite applies to every command; chunk position
  0 exactly at the six inference steps; the noisy warm-up keeps the base actions underneath identical for the first
  chunk and stays within the per-dimension cap (max |executed - base| / cap 0.795, mean |delta| 0.266).
- `check_zero_residual_run1_unclipped.*`: the first run, which compared with the unclipped base action and failed
  (max difference 0.0242, from 30 base action entries outside [-1, 1]); kept as the record of why the comparison
  clips.
- `smoke/train.log`, `smoke/eval.log`, `smoke/eval/`: `train_online_sac.py` on task 6, 3 episodes of 30 steps (1
  warm-up), then `--eval` on init states 0-1, seed 0, called until exit code 0 (two calls, the first stopped at
  the per-process episode limit). Warm-up episode with non-zero residuals, `actor_loss` logged twice after it, checkpoint with
  `chunk_len` 10 and `warmup_exploration` 1, replay chunk positions 0..9 with next positions one ahead,
  `provenance.jsonl` in the checkpoint and eval folders, comparison written (base 0/2, residual 0/2: a pipeline
  check, not a result). The checkpoint, replay buffer and W&B files are not committed (184 MB).

**Gate 2: tests and mutation checks (Kaggle, CPU only, 4 cores).** `kaggle_sac_fix_checks.ipynb` clones `014bce4`,
applies the fix as a patch from a private dataset, checks each file's sha256, and runs the full test suite, the
invariant checker and `tools/mutation_check.py` on the three changed modules.

| Run | Patch sha256 | pytest | Invariants | `policy.py` | `sac_residual.py` | `train_online_sac.py` |
|---|---|---|---|---|---|---|
| `kaggle_run1/` | `3bb1928b…c199` | 1174 passed, 1 skipped | pass | 7/7 killed | 38/79 | 41/73 |
| `kaggle_run2/` (new tests) | `5f721f22…65f3` | 1192 passed, 1 skipped | pass | 7/7 killed | 74/79 | 64/73 |

Run 1's survivors led to `tests/test_sac_residual_known_answers.py` (features, tanh-Gaussian log-probability and
log-std clamp, every loss `update()` reports, replay sampling, shaping) and to new tests in
`tests/test_sac_residual_chunks.py` (default positions, chunks of two, start-steps noise, which arm gets the head,
deterministic hard-reset evaluation, diagnose noise and seeds, folder creation). After run 2, the test of the
default success fraction was corrected (its batch was larger than the success set, which caps forced draws); it now
fails on that mutant (checked locally). On the final code as committed, locally (CPU only): `pytest tests/ -q` 1193
passed, invariant checker pass. The survivors kept, with the reason each cannot change a result:

- `dim=-1` -> `dim=1` in `features` (`torch.cat`), `sample` and `update` (`.sum`): the tensors are 2-D.
- `zero_grad(set_to_none=True)` -> `False` on the critics after the actor step: the critic step zeroes its
  gradients before its own backward pass either way.
- `evaluate`: `sys.path.insert(0, ...)` -> `insert(1, ...)` (no module of that name earlier on the path);
  `torch.load(weights_only=False)` -> `True` (fails loudly on a checkpoint it cannot load, never a wrong number);
  `flush=` and the percentage in printed lines.
- `diagnose`: rounding in a printed line, `flush=`, and `pretrained_vision=False` -> `True` for the untrained head
  (its output layers start at zero, so its output does not depend on the image encoder).
