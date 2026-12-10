# Residual SAC, task 6 at `n_action_steps` 10: run `nas10_run3`, replay seeded with constant-offset successes (Kaggle, 2026-12-09)

Run 3 of `rl_based_tuning/README.md` ("Run 3", option 2, stated before any collection episode). It is run 1
(`week6/sac_residual_task6_nas10_run1/`) with one change: before episode 1, the replay is loaded with successful
episodes in which a constant arm offset (step 19's offsets) was added to the base on training init states where
the base failed. The private kernel `swagatk/sac-residual-nas10-run3` (2 x Tesla T4) ran the two stages of
`rl_based_tuning/kaggle_sac_residual.ipynb`, code at `9c5a146` in both:

- version 1, stage `"collect"` (notebook `e737bc8`; `kernel-metadata.json`, `collect/kaggle_kernel_v1.log`);
- version 2, stage `"train"` (notebook `4b5553a`; `kernel-metadata_v2.json`, input: version 1's output;
  `train/kaggle_kernel_v2.log`);
- version 3, stage `"eval"` (notebook `60c1b81`; `kernel-metadata_v3.json`, inputs: version 2's output and
  `swagatk/sac-residual-nas10-run1`; `eval/kaggle_kernel_v3.log`).

**Collection: gate passed.** 24 seed episodes (6,255 transitions) on 9 of the 12 training init states where the
base failed all 3 episodes.

**Training outcome: H4 not met; H2'' fails for seeds 0 and 2.** Training success over episodes 6-100 was 101/285,
against run 1's 106/285 on the same episodes (56 / 61 discordant, one-sided exact McNemar p = 0.71). The seeds did
not raise training success that could be detected.

**Held-out outcome: H1'' not met; the run-3 residual is worse than the base.** 19/90 against the base's 52/90 on
the same 90 held-out episodes (42 / 9 discordant, exact McNemar p = 3.4e-6, 95% interval -47.1 to -21.7 points),
and worse than run 1's residuals on the same episodes (46/90, p = 0.00014).

## Collection (version 1)

- Training init states 10-49, 3 base episodes each (episode seeds 3,500,000 + k). The 12 states that failed all 3
  got the 20 constant arm offsets of step 19 (offset ids 0-19, gripper 0, divided by the residual cap and clipped
  to [-1, 1]; episode seeds 3,600,000 + id). Successful offset episodes were kept, at most 3 per state (the lowest
  ids). Gate: at least 5 kept episodes on at least 2 states.
- Four shards, one per 10 states, all with exit code 0 (11:34 to 13:18, Kaggle clock); clean tree at `9c5a146` in
  every `collect/shard_<i>/provenance.jsonl`. The session ran the full test suite first (1247 passed, 1 skipped).
  The one traceback in the kernel log is MuJoCo's EGL context destructor in the notebook's EGL check, as in runs 1
  and 2; the collection logs hold none.

From `collect/summary.txt` and `collect/seed_manifest.json`:

- base: 53/120 on the 40 training states; 12 states failed all 3: 10, 12, 14, 20, 21, 22, 27, 29, 35, 37, 42, 46;
- offsets on those 12 states: 49/240, per state 0, 2, 0, 0, 7, 11, 1, 5, 4, 4, 11, 4 of 20 (in the order above);
- kept: 24 episodes, 6,255 transitions, on states 12, 21, 22, 27, 29, 35, 37, 42, 46; gate passed;
- offset components executed clipped (stated before the run): of the 24 kept episodes, 17 have none, 4 have one
  arm component and 3 have two above the cap (`clipped_arm_dims` in the manifest). The seeds are step 19's offsets
  only up to that clip.

Checks before reading (`checks/check_run3_collect.py`, run on the downloaded output): commit and clean tree in all
shards; every training state has exactly 3 base rows and every qualifying state exactly 20 offset rows, nothing
else; step counts agree with success (520 steps for every failure); the kept count recomputed from the CSVs (24)
equals the manifest's; the manifest loads through the training loader (`load_seed_replay`: gate, sha256 of every
file, no evaluation init state among the seed states); every stored delta is constant within its episode and equal
to its offset id's; one success bonus per episode, and the total reward is 24 x (1 + 20) - 0.01 x (6,255 - 24) =
441.69 as stored.

## Training (version 2)

- Three training runs at once (seeds 0, 1, 2), 100 episodes each; every flag at run 1's value plus
  `--seed_replay .../collect_run3/seed_manifest.json` (full list in `train/provenance_seed<s>.jsonl`). The replay
  holds the 6,255 seed transitions as protected rows (never overwritten, all flagged as successes) plus run 1's
  online capacity of 20,000.
- Clean tree at `9c5a146` in all three provenance records; lerobot `b6ec006`, torch 2.11.0, MuJoCo 3.13.0, robosuite
  1.4.1. Test suite first: 1247 passed, 1 skipped. Notebook settings of both sessions: `train/notebook_settings.jsonl`.
- All three runs finished in the one session with exit code 0 (started about 15:03; seed 1 finished at 17:40,
  seed 0 at 19:01, seed 2 at 19:09, Kaggle clock). The kernel log's one traceback is the EGL destructor again; the
  training logs hold none.

Checks before reading (`checks/check_run3_train.py`, run on the downloaded output):

- each log reports the manifest loaded (sha256 `cb1d9cca...`, 24 episodes, 6,255 transitions) and "replay starts
  with 6255 protected seed transitions; 6255 flagged successes";
- in each saved replay buffer, `protected` is 6,255 and the first 6,255 rows equal the seed transitions exactly
  (image, state, delta, reward, terminal, base action) and are all flagged, after the online part had wrapped
  around (size 26,255);
- each checkpoint has episode index 99 and a success history of 100 entries equal to the per-episode lines in
  `train/logs/`;
- every episode 1-100 of each seed started from the same init state as the same episode of run 1
  (`week6/sac_residual_task6_nas10_run1/train/logs/`), so the H4 pairing is valid;
- H2'' and H4 recomputed locally match `train/h2_training_success.txt` and `train/h4_training_vs_nas10_run1.txt`;
- the `collect_run3/` folder in version 2's output is byte-identical to version 1's.

## Results

Successes per training episode, from each checkpoint's `success_history`. The base alone on the same training init
states, soft reset, no noise: 21/40 (52.5%, `week6/sac_residual_base_nas10/`).

| Seed | Warm-up (eps 1-5) | Eps 1-20 | 21-40 | 41-60 | 61-80 | 81-100 | Eps 6-100 | Run 1, eps 6-100 | One-sided Fisher p vs 21/40 | H2'' |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 3/5 | 8 | 10 | 5 | 5 | 8 | 33/95 (34.7%) | 30/95 | 0.0423 | fails |
| 1 | 1/5 | 6 | 8 | 10 | 9 | 8 | 40/95 (42.1%) | 43/95 | 0.1791 | holds |
| 2 | 2/5 | 4 | 7 | 9 | 4 | 6 | 28/95 (29.5%) | 33/95 | 0.0100 | fails |

H4 (primary): pooled over the three seeds, episodes 6-100, 285 pairs with run 1: run 3 101, run 1 106; 56 episodes
succeeded only in run 3 and 61 only in run 1; one-sided exact McNemar p = 0.71, so H4 is not met.

H4 per training seed (reported, not tested; stated before the run): seed 0: 18 only run 3 / 15 only run 1 (p =
0.36); seed 1: 21 / 24 (p = 0.72); seed 2: 17 / 22 (p = 0.83).

Training success on the seeded states alone (reported, not tested; stated before the run), episodes 6-100 pooled
over the seeds, same episodes in both runs:

| Init states | Run 3 | Run 1 |
|---|---|---|
| the 9 seeded states | 14/48 | 11/48 |
| qualifying, no offset succeeded (10, 14, 20) | 0/21 | 2/21 |
| the other 28 training states | 87/216 | 93/216 |

Mean |delta| per action dimension, as a fraction of the per-dimension cap, from the `[train]` log lines (ranges over
the 7 dimensions):

| Seed | Episode 1 (warm-up) | Mean over eps 6-20 | Mean over eps 81-100 |
|---|---|---|---|
| 0 | 0.26-0.29 | 0.34-0.46 | 0.54-0.65 |
| 1 | 0.26-0.29 | 0.49-0.66 | 0.42-0.55 |
| 2 | 0.25-0.29 | 0.37-0.55 | 0.50-0.59 |

## Reading of the training results

- By the reading stated before the run, H4 is not met: giving the learner the successes a persistent perturbation
  finds does not raise training success at this budget. The difference from run 1 is -5 successes in 285 pairs;
  seed 0 is +3, seeds 1 and 2 are -3 and -5.
- The +3 on the 9 seeded states (14/48 against 11/48) is the direction the seeds aim at, but it is untested, small
  and smaller than the -6 on the other 28 states. It does not count as evidence for the method.
- H2'' fails for seeds 0 and 2 (run 1: seeds 0 and 2; run 2: seed 2). As before, training episodes execute the
  stochastic head, so H2'' does not separate the learned residual from the exploration.
- Caveat on H4 (stated before the run): episodes within one training run share the learner and are not
  independent; the test treats them as independent pairs.
- No setting is changed on the strength of these numbers; H1'' is read from the evaluation stage either way.

## Held-out evaluation (H1'', version 3)

Each training seed's final checkpoint (episode index 99) against the base on held-out init states 0-9, training
seed 0 on evaluation seeds 18-20, seed 1 on 21-23, seed 2 on 24-26 (90 episodes not used in any earlier run); the
residual is deterministic (tanh of the mean), hard resets. Run 1's three final checkpoints were evaluated on the
same 90 episodes in the same session (reported, not tested, as registered). The base ran in this session too.
All 18 evaluation jobs finished with exit code 0 (21:23 to 22:30, Kaggle clock), after the test suite (1247
passed, 1 skipped).

Checks before reading: `tools/validate_run.py` passes on all 18 evaluation folders (`eval/seed_<s>/seed<e>/` and
`eval/seed_<s>_nas10_run1/seed<e>/`: task 6, its evaluation seed, init states 0-9 once each, one commit `9c5a146`,
clean tree, `n_action_steps` 10); the same check given a wrong evaluation seed fails, as it should. Every
provenance record names the checkpoint of its own run and training seed. The six checkpoints the session loaded
are byte-identical (sha256) to those archived from run 3 version 2 and run 1 version 1. The job logs hold no
traceback; the one in the kernel log is MuJoCo's EGL context destructor from the notebook's EGL check, as before.
The counts, tests and intervals below were recomputed locally from the CSVs (`checks/check_run3_eval.py`) and
match the notebook's reports. The session's settings line: `eval/notebook_settings_eval.jsonl`.

| Training seed | Evaluation seeds | Base | Run 3 residual | Only base / only run 3 | Exact McNemar p | 95% interval, run 3 - base | Run 1 residual (same episodes) |
|---|---|---|---|---|---|---|---|
| 0 | 18, 19, 20 | 17/30 | 7/30 | 13 / 3 | 0.021 | -49.0 to -4.6 points | 13/30 |
| 1 | 21, 22, 23 | 17/30 | 3/30 | 16 / 2 | 0.0013 | -58.3 to -18.3 points | 15/30 |
| 2 | 24, 25, 26 | 18/30 | 9/30 | 13 / 4 | 0.049 | -48.9 to -0.1 points | 18/30 |
| Pooled (90 distinct episodes) | 18-26 | 52/90 (57.8%) | 19/90 (21.1%) | 42 / 9 | 3.4e-6 | -47.1 to -21.7 points | 46/90 (51.1%) |

Reported, not tested: run 1 against the base on these episodes, 46 vs 52 (20 / 14 discordant, p = 0.39, -19.2 to
+7.0 points; per seed 13, 15, 18 vs 17, 17, 18); run 3 against run 1, 19 vs 46 (38 / 11 discordant, p = 0.00014,
-41.6 to -14.6 points). Intervals as in runs 1 and 2 (exact, conditional on the discordant count;
`paired_difference_ci` in `noise_reachability/compare_action_steps.py`). Reports:
`eval/seed_<s>/comparison_base_vs_residual.txt`, `eval/seed_<s>_nas10_run1/comparison_nas10_run1.txt`,
`eval/comparison_pooled.txt`, `eval/comparison_pooled_vs_nas10_run1.txt`.

H1'' (at least 10 more successes than the base, ahead for each seed, p < 0.05) is not met: run 3 has 33 fewer
successes, is behind for every seed, and is behind with p < 0.05 pooled and for each seed.

Not available, as in run 2: the per-dimension mean |delta| on the held-out episodes; the evaluation path does not
log it.

## Overall reading

- Run 3 is a negative result on all three registered tests. Seeding the replay with constant-offset successes did
  not change training success (H4), and its deterministic residual damages the base on held-out episodes (H1''),
  as run 2's and pilot 2's did, while run 1's residuals, evaluated on the same episodes in the same session, do
  not (46/90 vs 52/90; 47/90 and 49/90 on evaluation seeds 0-8 and 9-17).
- As in run 2, the damage shows only in the deterministic policy: training success with exploration on (101/285)
  was level with run 1's (106/285), and the same session reproduces run 1 near its earlier level.
- Not tested, one candidate explanation shared with run 2: both changes fill the replay with whole episodes
  displaced in one direction (one exploration draw per episode in run 2, a constant offset in run 3's seed rows,
  which stay in every minibatch's success share for the whole run). The actor's mean, which evaluation executes, is
  fitted to the critic on that data without being executed itself during training.
- By the reading stated before the run (`rl_based_tuning/README.md`, "Run 3"): neither H4 nor H1'' is met, so
  seeding the replay with such successes does not help at this budget, and with runs 1 and 2 this closes residual
  SAC on task 6. Stage 2 is next.

## Files

- `kernel-metadata.json`, `kernel-metadata_v2.json`: the Kaggle kernel as pushed, versions 1 and 2.
- `collect/`: summary, seed manifest, per-shard provenance and CSVs, shard logs, notebook settings, kernel log.
- `train/`: H2'' and H4 as written by the notebook, provenance per seed, training logs, notebook settings, kernel log.
- `eval/`: per evaluation seed folders (CSVs, provenance, reports) for run 3 (`seed_<s>/`) and run 1
  (`seed_<s>_nas10_run1/`), pooled reports, job logs, the session's settings line, kernel log.
- `checks/`: the three scripts used for the checks above (`check_run3_eval.py` for the evaluation, run as
  `python checks/check_run3_eval.py <version-3 output>/sac_residual_task6`). Run from the repo root with the repo on `PYTHONPATH`:
  `python checks/check_run3_collect.py <version-1 output>/sac_residual_task6` and
  `python checks/check_run3_train.py <version-2 output>/sac_residual_task6` (the second also compares against the
  version 1 archive below).
- Not in git: checkpoints, replay buffers, seed episodes and offline W&B: `~/archive/efficient_vla/`
  `sac-residual-nas10-run3-v1-collect/`, `sac-residual-nas10-run3-v2-train/` and `sac-residual-nas10-run3-v3-eval/`, each with `SHA256SUMS`, mirrored to
  the private HF dataset `swagatk/constant-noise-expert-iteration`.
