# Residual RL on a frozen SmolVLA (LIBERO-10)

A small residual head is trained with SAC on top of the frozen base policy. The head's correction is added
to the base action in env action units, capped per dimension at `--residual_scale_std` (default 0.15) times
that dimension's action standard deviation in the base policy's training data, or at `--residual_scale` for
every dimension if that is given.

## Hypothesis

Interaction adds information that the demonstrations the base policy was trained on do not contain, so a
residual trained by RL on one task should raise that task's success on held-out init states above the base
policy, measured on the same episodes. For the run to count as a result, the paired difference on held-out
init states 0-9 x 3 evaluation seeds (30 paired episodes per training seed, 3 training seeds) has to be
positive across training seeds, with an exact McNemar test on the pooled pairs. No target size is claimed
before the first valid run; week 5's numbers are not a valid baseline for one (see below).

Stated 2026-12-04, before the first run with the fix of `7ffa999` (task 6, `n_action_steps` 10, training seeds
0, 1, 2, 100 training episodes each, all other flags at their defaults); amended
2026-12-05, before any training, after the fresh-context review: H1 first reused the same 30 base episodes for
every training seed (48/90 pooled), which counts each base outcome three times and, in the reviewer's
simulation of a residual with no effect, gave "residual better, p < 0.05" in about 6.5% of trials instead of
about 1.7% with fresh base episodes. Each training seed s is now evaluated on its own evaluation seeds
(0-2, 3-5, 6-8 for s = 0, 1, 2; `EVAL_SEEDS_BY_TRAIN` in `kaggle_sac_residual.ipynb`), base and residual on
the same episodes, so the 90 pooled pairs are distinct episodes. (`run_sac_residual.sh` still evaluates every
training seed on the same seeds; it is not the H1 path.) Also amended: the preflight check is off
(`--preflight_episodes 0`; with the base at 21/40, the notebook's 0-of-3 preflight would stop a seed by chance
about 11% of the time). Baselines, the base alone through this code
(`week6/sac_residual_base_nas10/`): 16/30 on init states 0-9 x seeds 0-2 (training seed 0's episodes), and
21/40 on training init states 10-49. The base on seeds 3-8 runs in the eval stage, before its residual
results are read.

- H1 (held-out): over the 90 pooled pairs, the residual succeeds on at least 10 more episodes than the base
  (+11 points), is ahead of the base for each training seed, and the exact McNemar p < 0.05. +10 is about the
  smallest net gain that can reach p < 0.05 with 90 pairs: 15 vs 5 discordant (net +10) or 21 vs 9 (net +12)
  is needed, 12 vs 3 at the least (net +9).
- H2 (training, no collapse): after the 5 warm-up episodes, training success over episodes 6-100 is not below
  the base's 21/40 on the training init states (Fisher exact p >= 0.05 for a deficit, per seed); pilots 1 and 2
  fell below it.
- Reading: H1 met means a residual raises task 6 at `n_action_steps` 10, and the next step is more tasks. H1
  not met with H2 met means no gain shown at this size (the pooled difference and its exact 95% interval are
  reported either way). The residual behind the base with p < 0.05, or H2 failing, is a negative result like
  pilots 1 and 2. Hyperparameters are not changed on the held-out episodes: any change after this run is
  chosen on training init states and re-tested on new evaluation seeds.

Run 1 (`nas10_run1`, 2026-12-05/06, `week6/sac_residual_task6_nas10_run1/`): negative. H2 fails for training
seeds 0 and 2 (30/95, 33/95 against 21/40) and holds for seed 1 (43/95); H1 is not met (held-out, 90 pairs:
base 51/90, residual 47/90, exact McNemar p = 0.60, 95% interval of the difference -16.8 to +8.8 points).

### Run 2: persistent exploration (option 1, stated 2026-12-06, before any code)

Run 1's training episodes executed a residual drawn afresh at every step from the head's tanh-Gaussian, the
form of perturbation that the noise-reachability study found least able to reach new successes: SmolVLA's
flow noise drawn afresh at every inference solved 1/160 episodes on resistant states, held for the episode
9/160 on the same states (drifting at correlation 0.5 per inference also 9/160), and 50/800 held over all of
them, with noise drifting at correlation 0.9 per inference keeping 42/800 (step 18:
`week6/noise_reachability_step18_kaggle/README.md`, `noise_reachability/README.md`). For an arm offset the same contrast was
not shown (step 20: redrawn 19/400 against constant 25/400, p = 0.22), so the evidence is mixed. Run 2
changes only how the exploration is drawn: the standard-normal draw inside the head's tanh-Gaussian follows
an AR(1) process per step, `eps_t = rho eps_(t-1) + sqrt(1 - rho^2) xi_t`, with `rho = 1` (`--exploration_rho
1`): one draw per episode, so the executed residual `tanh(mean(s) + std(s) eps)` keeps one direction of
exploration for the episode while still depending on the state. Each step's draw is still N(0, 1), so the
per-step distribution of the executed residual is the policy's own; only its correlation in time changes.
The SAC updates are unchanged (SAC learns from any behaviour), and so is evaluation (deterministic, tanh of the
mean). Everything else is run 1's: task 6, `n_action_steps` 10, training seeds 0, 1, 2, 100 episodes, 5
warm-up episodes (which also use the persistent draw), the same flags. With the same training seeds, each
episode starts from the same init state with the same environment seed as in run 1 (both come from the
training seed and the episode only; a resumed session now draws the same init states as an unbroken one,
which run 1, finished in one session, drew), so the two runs pair episode by episode.

- H3 (primary for the question of exploration): pooled over the 3 seeds, training success over episodes
  6-100 is higher than run 1's 106/285 on the same 285 (seed, episode) pairs, exact one-sided McNemar p < 0.05.
  The net gain this needs depends on the number of discordant episodes: +14 (4.9 points) if 60, +18 (6.3
  points) if 100, +22 (7.7 points) if 140.
- H1' (held-out, same rule as H1, new evaluation seeds): on init states 0-9 x evaluation seeds 9-11, 12-14,
  15-17 for training seeds 0, 1, 2 (90 distinct episodes never used before), the residual succeeds on at
  least 10 more episodes than the base, is ahead for each training seed, and the exact McNemar p < 0.05.
- H2' (as H2): per seed, training success over episodes 6-100 not below the base's 21/40 (one-sided Fisher
  p >= 0.05).
- Reported, not tested: run 1's residuals on the same 90 held-out episodes, and run 2 against run 1 there
  (exact McNemar and 95% interval), with the per-dimension mean |delta|.
- Caveat on H3: episodes within one training run are not independent (they share the learner), and the
  pairing is by init state and environment seed, not by policy; the test treats them as independent pairs, as
  H2 did.
- Reading: H3 met means the form of exploration mattered for training success; H1' met means the residual
  raises task 6 (then more tasks). H3 not met: no effect of persistent exploration shown at this budget, and
  option 2 (replay seeded with successes found by persistent noise) is next. H1' not met with H3 met: better
  exploration did not turn into a better deterministic residual at 100 episodes. `rho` is fixed at 1 before
  the run and not tuned on any of these episodes.

Run 2 (`nas10_run2`, 2026-12-07/08, `week6/sac_residual_task6_nas10_run2/`): negative. H3 not met (109 vs run 1's
106 of 285, one-sided p = 0.43); H2' fails for seed 2 (31/95); H1' not met, and the residual is behind the base
(held-out, 90 pairs: base 55/90, residual 28/90, exact McNemar p = 2.5e-5, 95% interval -39.0 to -16.3 points;
run 1's residuals on the same episodes 49/90).

### Run 3: replay seeded with successes found by a persistent arm offset (option 2, stated 2026-12-09, before any code)

Run 2 read as stated: persistent exploration inside SAC changed nothing in training and its deterministic residual
fell below the base. Option 2 keeps SAC's own exploration (run 1, `--exploration_rho` unset) and instead puts, before
the first update, transitions of successful episodes on training init states the base fails, found by a constant
perturbation held for the episode. Reason: the noise-reachability study found that a perturbation held for the
episode and found by search solves resistant states that per-step perturbation does not (steps 8, 11, 18), and that a
constant *arm offset* does about as well as constant flow noise (step 19: 55/800 against 50/800; on task 6, states 12
and 8, 7 and 8 of 100). The offset, not the flow noise, is used because it lives in the residual's own action space:
an episode run with delta held at `offset / max_residual` is exactly an episode of some residual policy, so its
transitions are valid replay with the delta actually executed. Flow-noise successes have no such delta.

Collection (stage `"collect"`, once, shared by all training seeds; `train_online_sac.py --collect_seeds`):

1. Base alone on each training init state 10-49, 3 episodes each (episode seeds 3,500,000 + k), soft resets as in
   training (120 episodes). A state qualifies if the base fails all 3.
2. On each qualifying state, 20 constant offsets (ids 0-19): `make_offset(100_000 + id, 1)` of
   `noise_reachability/action_offset.py` (step 19's matched size), gripper component set to 0 (inert, step 19), divided
   by the residual cap per dimension and clipped to [-1, 1], so the residual's cap bounds it (the matched sizes are
   0.33-0.8 of the cap on the arm dimensions). Episode seeds 3,600,000 + id.
3. The transitions of each successful offset episode are stored with the reward training uses; at most 3 per state
   (lowest ids first), so no single state dominates the replay. Failed offset episodes are not stored.

Gate: at least 5 stored successful episodes, over at least 2 states. Otherwise there is no run 3: the reading is that
the offset did not reach task 6's base-failing training states at this budget, and the residual-SAC line is closed.

Training (`--seed_replay <collection folder>`): every stored transition is loaded into the replay before episode 1,
flagged as from a successful episode (so it enters the 20% success share of each minibatch), and kept for the whole
run (a protected part of the buffer the ring never overwrites; the online capacity stays 20,000). Everything else is
run 1's: task 6, `n_action_steps` 10, training seeds 0, 1, 2, 100 episodes, 5 warm-up episodes, the same flags and
the same training init state and environment seed per episode, so run 3 pairs with run 1 episode by episode. No
setting is tuned on these episodes.

- H4 (primary, training): pooled over the 3 seeds, training success over episodes 6-100 is higher than run 1's
  106/285 on the same 285 pairs, exact one-sided McNemar p < 0.05 (same test and caveat as H3).
- H1'' (held-out, same rule as H1): on init states 0-9 x evaluation seeds 18-20, 21-23, 24-26 for training seeds
  0, 1, 2 (90 episodes never used before), the residual succeeds on at least 10 more episodes than the base, is ahead
  for each training seed, and the exact McNemar p < 0.05.
- H2'' (as H2): per seed, training success over episodes 6-100 not below the base's 21/40 (one-sided Fisher p >= 0.05).
- Reported, not tested: the collection (base and offset counts per state); run 1's residuals on the same 90 held-out
  episodes and run 3 against run 1 there; training success of runs 1 and 3 on the seeded states alone. Added
  2026-12-09 after the code review, before any collection episode: per kept episode, how many arm components of the
  offset exceed the cap and are executed clipped (9 of offset ids 0-19 have at least one), so the seeds are step 19's
  offsets only up to that clip; and H4 per training seed alongside the pooled test.
- Reading: H4 met means successes found by a persistent perturbation, given to the learner, raise training success;
  H1'' met means the residual raises task 6 on held-out states. Neither met: seeding the replay with such successes
  does not help at this budget, and with runs 1 and 2 this closes residual SAC on task 6 (Stage 2 is next). H4 met
  without H1'': the gain stays on the training states. The residual below the base on held-out episodes with
  p < 0.05 is reported as a negative result, as run 2's was.

Run 3 (`nas10_run3`, 2026-12-09, `week6/sac_residual_task6_nas10_run3/`): negative. The collection passed its gate
(24 seed episodes, 6,255 transitions, on 9 of the 12 states where the base failed all 3 episodes). H4 not met (101
vs run 1's 106 of 285, one-sided p = 0.71); H2'' fails for seeds 0 (33/95) and 2 (28/95); H1'' not met, and the
residual is behind the base (held-out, 90 pairs: base 52/90, residual 19/90, exact McNemar p = 3.4e-6, 95% interval
-47.1 to -21.7 points; run 1's residuals on the same episodes 46/90). By the reading above, this closes residual
SAC on task 6 (runs 1-3); Stage 2 is next.

## Files

- `train_online_sac.py`: training and paired evaluation (thin CLI; `--help` lists every flag).
- `sac_residual.py`: residual head, replay buffer and SAC update (no env, base policy or checkpoint I/O).
- `run_sac_residual.sh`: the exact commands for reported runs (train per seed, evaluate base once, evaluate
  each residual paired with the base episodes).
- Shared code in `vla_core/`: `envs.py` (LeRobot's `LiberoEnv`, built as lerobot-eval builds it),
  `policy.py` (frozen base policy with lerobot-eval's per-step processing), `residual.py`, `evaluation.py`.
- `kaggle_sac_residual.ipynb`: the task-6 pilot on Kaggle (stages `verify`, `train`, `eval`; see its first cell).
- `train_online_ppo.py`: retired, refuses to run (reasons below).

## Protocol

- Training episodes start from benchmark init states 10-49 (`--train_init_states`), evaluation uses 0-9,
  the init states of `baseline_performance/results_300926`; the script refuses overlapping sets.
- Evaluation: hard resets, deterministic residual (tanh of the mean), and the same env seed and noise seed
  for base and residual on each (seed, init state). Results are `per_episode_<policy>.csv` in the format of
  `baseline_performance/per_episode.csv`; `comparison_base_vs_residual.txt` is the output of
  `baseline_performance/compare_per_state.py`.
- Training uses soft resets (`--train_hard_reset 0`): one simulator for the whole run, which avoids the
  resource build-up behind FAIL-004; evaluation runs at most 10 episodes per process.
- The base policy defaults to `lerobot/smolvla_libero` with `--n_action_steps 10` and the `camera1`/`camera2`
  rename map: 216/300 (72.0%) on LIBERO-10 (`week6/noise_reachability_step0_kaggle/`). Pilots 1 and 2 ran
  `--n_action_steps 1` (57.0%, matching LIBERO-CTRL, `week6/smolvla_libero_lerobot_eval_kaggle/`); the default
  changed on 2026-12-04, and `kaggle_sac_residual.ipynb` sets the value explicitly. `--policy_path HuggingFaceVLA/smolvla_libero
  --n_action_steps -1 --rename_map '{}'` selects the older checkpoint behind `results_300926`.
- Residual size per dimension (after pilot 1): rotation actions have std 0.04-0.08 against 0.34-0.44 for
  translation, so one cap for all dimensions is either useless for translation or large for rotation. The
  default cap is 0.15 std: about 0.05-0.07 for translation, 0.006-0.012 for rotation, 0.15 for the gripper.
- Critic warm-up (after pilot 1): the first `--warmup_episodes` (default 5) update only the critic, so the actor
  does not follow an untrained critic. Since 2026-12-04 they execute the untrained head's exploration noise
  (`--warmup_exploration 1`, the default): with the zero residual of pilots 1-2 (`--warmup_exploration 0`) every
  warm-up transition had delta = 0, so the critic never saw how Q changes with delta and the actor's first
  updates followed an untrained dQ/d(delta). Pilot 1's diagnostic found this noise harmless to the base policy.
- Chunk position (2026-12-04): with `n_action_steps` > 1 the base policy infers once and then executes its queued
  actions open-loop, so the same base action means different things at different chunk positions. The head
  sees the position as a one-hot (`HeadConfig.chunk_len`, read from the base policy's queue by
  `vla_core.policy.BasePolicy.chunk_position`), and the replay buffer stores it for both observations of a
  transition. The residual itself is still applied at every step (closed-loop on top of the chunk). Checkpoint
  format `sac_residual_env_units_v3`; v2 checkpoints (pilots 1-2) load as `chunk_len` 1, and evaluation refuses
  a head whose chunk length differs from the base's. Training logs the mean |delta| per dimension and the fraction of saturated
  outputs per episode.
- Provenance: training, evaluation and diagnostics each append a record (git commit and dirty state, packages,
  GPU, every flag) to `provenance.jsonl`: training and diagnostics in the checkpoint folder, evaluation in its
  output folder, with the checkpoint's run config, format and episode.
- Diagnostics: `--diagnostic base|noise` runs `--diagnostic_episodes` distinct training init states in the
  training environment without learning (base alone, or with the untrained head's exploration noise),
  writing `diagnostic_<mode>.csv`; the notebook's `diagnose` stage compares soft/hard resets and both
  residual sizes on the same episodes.
- Multi-session runs: `--time_limit_hours` stops before a new episode once the limit is passed (exit code 3);
  the replay buffer is saved next to the checkpoint (`--save_replay 1`, about 2 GB) and restored on
  `--resume_training`.

Memory: about 2 GB of RAM for the default 20,000-transition replay buffer at 128 px, plus the base policy.

## What was wrong before the October 2026 fix

Review of the scripts as they were at commit `85c02f8` (week 5):

**`train_online_sac.py` / `sac_residual_agent.py`**

1. The residual was added to the base policy's *normalised* action and the sum clamped to [-1, 1]. With
   mean/std normalisation that also clamps the base action to +-1 standard deviation of the training actions:
   translation commands were limited to about [-0.27, 0.40] (x), [-0.29, 0.47] (y), [-0.54, 0.35] (z)
   instead of [-1, 1]. With a zero residual the agent was not the base policy. The preflight check ran the
   base without the clamp, so it never saw this.
2. The residual was at most `residual_scale` (0.01-0.02) in normalised units, i.e. about 0.004 in env units
   for translation: too small to change an outcome.
3. Every episode did `env.reset()`, `set_init_state(...)`, then `env.reset()` again. LIBERO's second reset
   re-randomises the scene, so training and evaluation never used the benchmark init states.
4. Evaluation drew 10 random scenes per seed, ran the base in bfloat16 under autocast, and was compared with
   a `week1_baseline_failures.csv` that is not in the repo; the base was never measured in the same harness.

**`train_online_ppo.py` / `ppo_residual_agent.py`** bypassed LeRobot's pre/post-processors: the state was 7
joint angles + 1 finger (un-normalised) instead of eef position / axis-angle / gripper, the image was flipped
vertically only (mirrored), and normalised actions were executed as env actions.

The week-5 SAC results (`week5/`) therefore do not measure residual SAC. The algorithmic parts (twin Q,
target networks, tanh log-probability, terminal only on success, automatic entropy tuning) were correct and
are kept in `sac_residual.py`. `sac_residual_agent.py` and `ppo_residual_agent.py` stay at the repo root
only because `reproduce_task.py` imports them.

## Status

2026-12-04: fixes from the A0 review (noisy warm-up, chunk position, evaluation and diagnostic provenance, the
transition assembly moved out of `train()` into `TransitionAssembler` and tested with a fake base and env in
`tests/test_sac_residual_chunks.py`, `--n_action_steps` default 10). Not yet run on the real model. To repeat a
pilot exactly, pass `--n_action_steps 1 --warmup_exploration 0`. Before a new run: the real-model zero-residual
check at `n_action_steps` 10 against the base, the base on task 6 at 10 on the same GPU, and a hypothesis with
numbers written here.

2026-12-05: a training session stopped by `--time_limit_hours` or a signal recorded the episode it stopped
before as done, so each resumed session skipped one episode (found by the fresh-context review; fixed, with
`test_train_stopped_at_the_time_limit_resumes_without_skipping_an_episode`). Pilots 1 and 2 ran in one session each.

Later finding: both pilots used the base with `n_action_steps=1`. With 10 actions per inference the base
scores 216/300 (72.0%) on LIBERO-10 instead of 171/300 (`week6/noise_reachability_step0_kaggle/`); new runs
should use `--n_action_steps 10`.

- Pilot 1 (task 6, two seeds, 100 training episodes, commit `33f8740`): harness check passed (base 15/30
  through `vla_core` vs 14/30 through lerobot-eval), but training success fell to 3/100 and 12/100 against
  the base policy's 16/40 on the same init states. Negative result: `week6/sac_residual_task6_pilot1/`.
  Its diagnostic found the environment and the exploration noise harmless, so the learned residual caused it.
- Pilot 2 (commit `85c1e5e`, per-dimension cap 0.15 std, 5 warm-up episodes): training success 22/100 and
  29/100, near base + noise, but held-out evaluation (init states 0-9 x 3 seeds) fell from 15/30 to 3/30 and
  6/30 (pooled exact McNemar p = 0.0003). Negative result: `week6/sac_residual_task6_pilot2/`.
