# Run 3 (seeded replay): checks before launch (local, 2026-12-09)

Code for run 3 of `rl_based_tuning/README.md` ("Run 3", hypothesis stated before this code): seed collection
(`train_online_sac.py --collect_seeds`, `--collect_finalize`), seeded replay (`--seed_replay`, protected rows in
`ReplayBuffer`), the offset mode of `check_zero_residual.py`, and the notebook's `collect` stage. Also
`vla_core/provenance.py` now counts changes under `rl_based_tuning/` and `noise_reachability/` as dirty (an open
item since run 2: local runs with changed residual code were recorded clean).

## Tests

`tests/test_sac_residual_seed_replay.py` (36 tests, CPU, fake env and base): protected rows never overwritten, kept
through save/load and resume; the offset as the residual's delta (gripper 0, within the cap, executed as
`base + cap * delta`); state selection, per-state cap and gate; collection on a fake env (offsets only on states the
base always fails, stored transitions, episode seeds, time-limit boundary, a success on the last step, resumability,
refusal of evaluation states); finalize (merge of shards, refusal of incomplete, unplanned, doubly collected or
tampered collections); training from the seeded replay and its resume. Full suite: 1240 passed; invariant checker
passes.

## Mutation checks (`mutation/`)

- `sac_residual.py` (`add`, `load_protected`, `load`, `read_transitions`): 29 of 29 killed, after three tests were
  added for survivors of the first pass (a length mismatch in an array other than `reward`, loading into a buffer the
  size of the saved rows, the capacity boundary of the protected rows).
- `train_online_sac.py` (new functions, and `make_actor`): 103 of 120 killed, after tests were added for the first
  pass's real gaps (the collection's time limit, a success on the last step, a stored file that is not a whole
  success). The 17 survivors change nothing observable: arguments unused when there is no head (line 462: scale,
  image size and determinism of the base-only actor; line 485: determinism with a fixed delta); `print(flush=...)`
  (466, 497); `mkdir(parents=...)` of a folder whose parent exists (493); a larger episode buffer (476, `+ 2`);
  the length of an error message's list (538); JSON indent (573); `parts[1]` for `parts[0]` where every part has
  the same keys (602); `info.get("is_success", ...)`'s default, which the env always supplies (480); and lines
  820-827, `train()`'s own `on_step`, unchanged since `7ffa999` (whose survivors were justified then).

## Real-model smoke runs (local RTX 4090 Laptop, shared with another job; `smoke/`)

Commands: `smoke/run_smoke.sh` (collection) and `smoke/run_smoke_train.sh` (training and the offset check); logs
`smoke/smoke_attempt1.log` (first attempt), `smoke/smoke.log` (second attempt, GPU out of memory), `smoke/smoke_train.log`. The first attempt stopped at finalize with a real bug: with
`--collect_base_episodes 0` no `collect_base.csv` is written and finalize found no collection; finalize now reads the
planned states from each folder's provenance and refuses missing base episodes (tests added). The second attempt ran
out of GPU memory while another project's 10 training processes started; the collection was then finalized on CPU
and part 2 run when the GPU was free.

- Collection, short episodes (60 steps, state 10): the base fails, the state qualifies, one offset episode runs.
- Collection, full length (no base phase, states 11-12, offsets 0-1): offset 1 solved state 11 in 356 steps; its
  stored file has the constant delta `offset_delta(1)` at every step (gripper 0), one terminal transition with reward
  21, chunk positions 0-9 repeating, next-state and next-image links consistent; provenance cap equals run 1's.
  Manifest: 1 episode, 356 transitions (gate thresholds lowered to 1 for the smoke run only).
- Seeded training, 2 episodes of 40 steps then a resumed session to 3: the replay starts with the 356 seed
  transitions, all flagged as successes; the resumed session keeps them (436 = 356 + 2 x 40) and does not load them
  again; the saved replay's first 356 rows equal the seed file.
- `check_zero_residual.py --mode offset` (init state 11, 60 steps): ALL OK. A zero fixed delta equals the base policy
  bit for bit with the same outcome; offset 1 executes exactly `base + cap * delta` (max |diff| 0) with the same
  delta recorded at every step; the base actions underneath equal the base episode's for the first chunk
  (`smoke/offset_check.json`).

Not committed: `smoke/**/*.npz`, `smoke/**/*.pt`, `smoke/**/wandb/` (260 MB).
