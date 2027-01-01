# Which failures can a frozen SmolVLA fix by itself?

Base policy `lerobot/smolvla_libero@a24f1f3804` on LIBERO-10 through `baseline_performance/evaluate_all.py`
on Kaggle 2 x T4: 171/300 (57.0%) with `n_action_steps=1` (`week6/smolvla_libero_lerobot_eval_kaggle/`), and
216/300 (72.0%) with `n_action_steps=10`, the setting chosen in step 0 (`week6/noise_reachability_step0_kaggle/`).

SmolVLA generates each action chunk by integrating a flow from Gaussian noise. Some failures go away
when only that noise changes; others repeat on the same init states whatever the noise. On task 0 (Colab,
custom harness, 50 init states x noise seeds 1-3) 5 states were solved under all three seeds and 32 under
none; a best-of-3 oracle solves 36% against 20% for one seed, and failures repeat on the same states more
than chance allows (permutation p = 0.0001; `week6/task0_base_noise_seeds_colab/failure_overlap_s1-2-3.json`).

Methods that leave the network frozen and only choose the noise, at test time (RoboMonkey, VGAS, FM-Steer)
or with a learned noise policy (DSRL; "Noise Space Learning for VLA Adaptation", arXiv:2610.13943, which
reports SmolVLA on LIBERO-10 from 50.6% to 95.8% after about 240,000 training rollouts), can only reach
what the frozen generator can produce from some noise. This study measures, per init state, what the
frozen policy can reach (pass@k over noise seeds), and tests whether that predicts where noise-space
methods gain and where a weight update is needed.

Steps run in order; each step's design below is fixed before it runs. Sizes for steps 1-4 are reviewed once
step 0 gives the timing, and any change is written here before that step starts.

## Step 0: action steps per inference (the baseline setting)

**Why.** All our `lerobot/smolvla_libero` evaluations re-plan after every action (`n_action_steps=1`, the
setting LIBERO-CTRL used; `baseline_performance/reference_libero_ctrl/README.md`). The checkpoint predicts
50-action chunks and its config ships `n_action_steps=50`. "Same Scene, Different Answer" (NeurIPS 2026)
reports that re-planning at every step costs pi0.5 9-41 points, and arXiv:2610.13943 executes 10 of 50.
Every later step compares against the base policy, so the setting has to be settled first.

**Hypothesis.** On the four weak tasks (0, 4, 6, 8), executing 10 actions per inference raises success over
`n_action_steps=1` by at least 10 points: from 27/120 (task 0: 1, task 4: 10, task 6: 14, task 8: 2 of 30;
`week6/smolvla_libero_lerobot_eval_kaggle/per_episode.csv`) to at least 39/120.

**Run.** `n_action_steps` = 10 and 50, each on tasks 0, 4, 6, 8 x seeds 0-2 x init states 0-9 (120 episodes),
Kaggle 2 x T4 with `baseline_performance/kaggle_baseline_lerobot_eval.ipynb` (`N_ACTION_STEPS` and `TASKS`
in step 1), everything else as the 171/300 run. `run_step0_action_steps.sh` is the same command for a
Colab or local GPU; reported numbers come from Kaggle only, the machine of the `n_action_steps=1` run.

**Decision rule.** Each setting is compared with `n_action_steps=1` on the same 120 episodes
(`compare_action_steps.py`: paired by task, seed and init state, exact McNemar, Bonferroni alpha = 0.025 per
setting).

- A setting ahead with p < 0.025 qualifies; if both qualify the one with more successes wins, a tie goes to
  10. The winner is then run on all 10 tasks (300 episodes, Kaggle) and becomes the baseline for steps 1-4
  unless it is behind 171/300 with paired p < 0.05 (a gain on weak tasks bought with losses elsewhere).
- Otherwise `n_action_steps=1` stays the setting and its 171/300 stays the baseline.

**Result (October 2026): `n_action_steps=10`, 216/300 (72.0%).** Weak tasks: 57/120 at 10 (+25.0 points,
exact 95% interval +13.6 to +33.3, p < 0.0001) and 37/120 at 50 (p = 0.14, does not qualify). All 10 tasks
at 10: 216/300 against 171/300, p < 0.0001, no task lower. The hypothesis is supported, and the base policy
for steps 1-4 is `lerobot/smolvla_libero` with `n_action_steps=10`. Records and discussion:
`week6/noise_reachability_step0_kaggle/`.

## Step 1: per-state reachability (pass@k)

*Changed after step 0, before step 1 ran.* The first plan took tasks 0, 1, 4, 6, 8, 9: the four tasks then
weakest, and two with room in both directions. At `n_action_steps=10` tasks 1 and 9 succeed in 28/30 and
27/30 episodes, leaving little to measure, and task 7 (18/30) has become one of the weakest. Step 1 therefore
takes the five tasks below 70% at the new baseline: 0, 4, 6, 7, 8 (7, 14, 20, 18 and 15 of 30;
`week6/noise_reachability_step0_kaggle/nas10_all_tasks/`). These are "the weak tasks" from here on.

Base policy only, `n_action_steps=10`: tasks 0, 4, 6, 7, 8 x init states 0-9 x noise seeds 0-15 (800
episodes, Kaggle; seeds 0-2 are reused from `nas10_all_tasks/`), plus a repeat of seed 0 on the same 50 states
to measure run-to-run nondeterminism (step 0 already gave one: 115 of 120 weak-task episodes repeated).

Per (task, init state): successes out of 16, pass@k for k = 1..16 (unbiased estimator), and the class
*reachable* (pass@16 > 0) or *systematic* (pass@16 = 0).

**Hypothesis** (*restated after step 0, before step 1 ran*: the first version, "pass@16 at least twice pass@1
and at least a quarter of states systematic", was written for a 22% baseline; at the new one pass@1 is about
0.49, so the two parts could not both hold). On the weak tasks pooled:

- *headroom* = (pass@16 - pass@1) / (1 - pass@1), the share of single-sample failures that some noise seed
  fixes, is at least 0.5; and
- at least 5 of the 50 init states (10%) are systematic.

Consequences, fixed now: headroom below 0.5 means noise-space methods have little to gain, and steps 2-3 are
reconsidered before they run; fewer than 5 systematic states means step 4 is dropped.

Run-to-run nondeterminism: the repeat of seed 0 gives the share of episodes whose outcome changes with
nothing changed, reported against the share expected to change under a fresh noise seed (2p(1-p) per state,
p its success rate over the 16 seeds). `reachability.py` computes all of this.

**Result (October 2026): both parts hold.** Pooled pass@1 0.471 (377/800), pass@16 0.840, headroom 0.697;
8 of 50 init states systematic (task 0: 5; tasks 4, 6, 8: 1 each; task 7: none). Steps 2-4 go ahead as planned.
The repeat of seed 0 changed 0 of 50 outcomes against 12.4 expected under a fresh seed. Step-3 tasks by the
rule of step 3: 7 (most reachable states) and 0 (most systematic). Records and discussion:
`week6/noise_reachability_step1_kaggle/`. *Added 2026-11-04, exploratory:* a seed chosen per task on the
other states realises none of the headroom (tasks 0, 4, 6, 7: held-out headroom -0.025 against 0.664 in hindsight,
permutation p 0.554; `heldout_headroom.py`, in that folder).

## Step 2: training-free noise selection per chunk

At each inference draw N = 8 noise samples in one batch, generate 8 chunks and execute the one a score
picks. Candidate scores, none trained: (a) denoising acceleration, the curvature of the flow trajectory
(arXiv:2607.27933); (b) medoid, the chunk closest to the others (agreement between samples). The score and
N are chosen on init states 10-19 of the step-1 tasks; reported numbers are on init states 0-9, seeds 0-2.

**Hypothesis.** The chosen selector raises success on the weak tasks over the step-0 baseline by at least 10
points (paired exact McNemar p < 0.05), and its gain lands on reachable states: it solves at most 1 in 10 of
the systematic episodes. Selection per chunk can combine chunks that no single sampled trajectory produced,
so systematic states solved here are reported as a finding in their own right.

*Protocol, fixed after step 1 and before step 2 ran.*

- **Harness.** `eval_noise_selection.py` runs the base and the selectors through `vla_core` (LeRobot's
  `LiberoEnv` and processors, hard resets), not through lerobot-eval: the selector replaces SmolVLA's
  `sample_actions` on the policy instance (`noise_selection.py`), so it cannot run inside `lerobot-eval`. The
  base is therefore re-run in this harness on the same episodes, with the same environment and torch seed per
  (seed, init state), and "the step-0 baseline" above means this paired base. Its success on init states 0-9 x
  seeds 0-2 is compared with step 0's lerobot-eval run on those episodes (74/150, different noise draws, so not
  paired); a gap of more than 17 episodes (about two standard errors of the difference) means the harness is
  investigated before any selector result is read.
- **Selectors.** Scores in the policy's normalised action space, on the 10 executed actions and the 7 real
  action dimensions: `accel` (summed squared change of the denoising velocity between Euler steps; smallest
  wins) and `medoid` (smallest summed distance to the other samples). `first_n8` executes sample 0 of 8, the
  same computation without selection: a check that batching alone does not change success.
- **Selection stage.** Tasks 0, 4, 6, 7, 8 x init states 10-19 x seeds 0-1 (100 episodes per policy):
  `base`, `first_n8`, `medoid_n8`, `accel_n8`, `medoid_n16`, `accel_n16` (600 episodes). Rule: the
  `accel`/`medoid` policy with the most successes, ties to the smaller N and then to `medoid`. If it is not
  ahead of `base` on these episodes, step 2 is recorded as negative and the report stage does not run.
- **Report stage.** `base` and the chosen policy on tasks 0, 4, 6, 7, 8 x init states 0-9 x seeds 0-2
  (150 paired episodes each). "Systematic episodes" are the 8 step-1 systematic states x 3 seeds (24).
  `analyze_step2.py` computes both stages.
- **Checks before running** (local RTX 4090, shared): with one sample the wrapper returns the base policy's
  chunk bit for bit; 8 batched chunks match 8 single-sample calls with the same noise to 0.011 (bfloat16;
  the spread between samples is 0.35); one inference took 740 ms with 1 sample and 816 ms with 8.

**Result (October 2026): not supported.** The selection stage chose `accel_n8` (55 of 100 against base 52;
`first_n8`, no selection, 54). On the report episodes base 64/150, `accel_n8` 71/150: +4.7 points, exact 95%
interval -3.5 to +11.9, McNemar p = 0.30. Systematic episodes: 0 of 24 for both. Harness check: base 64 here
against 74 through lerobot-eval, within the 17 allowed. Step 3 goes ahead as planned. Records and discussion:
`week6/noise_reachability_step2_colab/`.

## Step 3: a learned noise policy (DSRL-style), small budget

A small actor maps the frozen policy's features to the noise fed into the flow, trained with SAC on task
success, network frozen (`vla_core/policy.py` for the base, `rl_based_tuning/` for the SAC code). Two tasks
picked from step 1: the weak task with the most reachable states and the one with the most systematic
states. Train on init states 10-49, report on init states 0-9 x seeds 0-2. Budget at most 3,000 training
episodes per task (Colab A100), far below the roughly 240,000 rollouts of arXiv:2610.13943.

**Hypothesis.** On each task the actor raises success by at least 10 points over the base (paired p < 0.05),
and on systematic states its success stays below a third of its success on reachable states.

*Protocol, fixed after step 2 and before step 3 ran.* Tasks 7 and 0 (step 1). Systematic states exist only on
task 0 (init states 2, 5, 6, 7, 8), so the second part of the hypothesis is tested on task 0 alone.

- **Decision and action.** One decision per inference, that is per executed chunk of 10 actions. The actor
  chooses the initial noise of the 10 executed positions on the 7 real action dimensions (70 numbers); the
  remaining entries of SmolVLA's 50 x 32 noise are drawn from N(0, 1) as usual. The actor's output is
  `noise_scale * tanh(x)` with `noise_scale = 2.5`, x Gaussian (SAC's squashed Gaussian), and its initial
  spread (std 0.45 before the tanh) makes an untrained actor's noise close to N(0, 1).
- **Observation.** The frozen policy's own prefix features: the VLM output over the image, language and state
  tokens, averaged over valid tokens (960 numbers), plus the first 8 entries of the normalised state. One extra
  prefix pass per inference computes them; the chunk itself comes from SmolVLA's unchanged `sample_actions`
  with the chosen noise. Nothing in SmolVLA trains.
- **Reward and MDP.** Reward 1 on the decision whose chunk reaches success, which ends the episode (terminal);
  0 otherwise. Discount 0.99 per decision. At the 520-step limit the last transition bootstraps from the
  final observation (not terminal).
- **SAC.** Twin Q and a tanh-Gaussian actor, MLPs of 3 x 256 with layer-normalised inputs, Adam 3e-4, batch
  256, tau 0.005, automatic entropy temperature starting at 0.01 with target entropy -70, 8 gradient updates per
  decision collected, done after each episode once the replay holds a batch. Replay holds every transition of
  the run. The first 20 episodes are warm-up: the executed noise is
  the base's own N(0, 1) draw clipped to +-0.999 * noise_scale, and only the critics train.
- **Training.** Init states 10-49, uniformly at random per episode; soft resets (`vla_core/envs.py`);
  `n_action_steps=10`; 1,500 episodes per task, one training seed, the two tasks in parallel on one A100.
  Training runs in processes of 25 episodes; each saves the learner, the log and its own new transitions as
  a replay part (parts are never rewritten), and the next process resumes. A crashed process is retried from
  the last save, at most 3 times in a row. These settings are not tuned: no run's result changes them.
- **Report.** The final actor, deterministic (`noise_scale * tanh(mean)`), and the base, on init states 0-9 x
  seeds 0-2 (30 paired episodes per task), hard resets, same environment and torch seed per (seed, init
  state). Exact McNemar and the exact 95% interval of the paired difference per task. Task 0 systematic
  episodes: init states 2, 5, 6, 7, 8 x seeds 0-2 (15), reachable: the other 15. "Below a third" is strict,
  so if the actor solves no reachable episode the second part counts as not met.
- **Checks before running.** CPU tests: the chosen noise replaces exactly the executed part of the drawn
  noise; the training loop, with a fake environment and policy, stores the transitions it executed (features,
  noise, reward, bootstrap) across a resume. On the real model (`check_step3_steering.py`, the notebook's step
  5): the wrapper with no chosen noise reproduces the base chunk bit for bit, passing the drawn noise back
  unchanged does too, and a fixed chosen noise gives the same chunk twice. Then a smoke run of 3 training
  episodes and 1 evaluation episode per policy through the runner (step 6).

**Result (October 2026): not a test of the hypothesis; SAC's critic diverged.** Q passed 100 by episode
100 on both tasks (rewards are 0 or 1) and ended at 1.0e11 (task 7) and 4.0e12 (task 0), with the
automatic temperature at 5.2e6 and 8.7e7. As measured, the final actors against the paired base: task 7
11/30 vs 18/30 (McNemar p = 0.092), task 0 8/30 vs 5/30 (p = 0.25), task 0 systematic episodes 0/15 for
both. Offline re-runs on the recorded task-7 replay reproduce the divergence; a critic regressed on Monte
Carlo returns is stable and predicts success (held-out AUC 0.89), but no critic separated noises clearly,
and the run's data cannot test that cleanly because the stored noise depends on the state. Records,
diagnosis and offline runs: `week6/noise_reachability_step3_colab/`.

## Step 3b: is there a noise signal a critic can learn?

Step 3's data cannot say whether the executed noise affects success in a way a critic can learn from the
policy's features: after warm-up its noise came from the actor, a function of the state. Here the noise is
the base policy's own N(0, 1) draw, independent of the state, so any held-out link between noise and success
is the noise's effect. No RL: base rollouts are logged, then a critic is fitted offline.

**Hypothesis.** On task 7 a critic regressed on Monte Carlo returns ranks held-out transitions of successful
episodes above failed ones by the noise's part of its value with AUC at least 0.55, and the 95% interval's
lower end is above 0.5. (0.55 is a judgement of the smallest signal worth a causal test, not derived.) If
so, the next test is causal: a critic-guided choice among sampled noises against the paired base on init
states 0-9 x seeds 0-2. If not, noise-space learning on task 7 has no detectable signal at this data size,
and step 4 follows.

*Protocol, fixed before the run.*

- **Data.** `lerobot/smolvla_libero` at revision `a24f1f3804` (as steps 0-1), `n_action_steps=10`, 520
  steps, the camera rename map, soft resets; task 7, init states 10-49 drawn per episode as in step 3 (none
  of the report states 0-9). 4 collection streams (`--seed` 0-3) x 250 episodes = 1,000 episodes, through
  `train_noise_sac.py` with every episode a warm-up episode and no updates (`--warmup_episodes 250
  --num_episodes 250 --updates_per_decision 0`). Per inference it stores the features (step 3's 968) and
  the executed noise of the 70 executed entries, scaled by `--noise_scale 5`: the clip at 0.999 x 5 touches
  only draws beyond 4.995 (about 2 of the run's roughly 3 million entries, expected), and the others equal
  the base's draw up to float rounding. Kaggle 2 x T4, two streams per GPU.
- **Split.** Episodes whose index in their stream is 4 mod 5 are held out (200 episodes); the critics train on
  the other 800. Nothing is tuned on the held-out episodes.
- **Critic.** Step 3's twin critic (3 x 256, layer-normalised input), min of the two heads, regressed by MSE
  on the Monte Carlo return of each decision (0.99^(decisions to the end) if the episode succeeded, else 0),
  Adam 3e-4, batch 256, as many updates as training transitions; 3 critics with seeds 0-2, averaged.
- **Measure.** For a held-out transition, the noise's part of its value is Q(s, a) minus the mean of Q(s, a_k)
  over 8 noises a_k drawn like the base's. Action AUC: the probability that this score is higher for a
  transition of a successful episode than of a failed one. 95% interval: percentile bootstrap over held-out
  episodes (2,000 resamples). Also reported: success AUC of Q(s, a) itself (whether the critic learned the
  state value at all), and a control with the noises shuffled across training transitions, which should give
  an action AUC near 0.5; if the control's interval excludes 0.5 the measure is biased and the result is not
  read.
- **Checks before running.** CPU tests of the analysis on synthetic data with and without a noise effect;
  on 10 synthetic datasets without one, 1 of the 20 intervals (critic and control) excluded 0.5
  (`calibration/step3b_null_calibration.json`; small critics on 4 features, so a sanity check of the
  measure, not an estimate of its error rate in the real run). The collection path is step 3's warm-up; on Kaggle the
  notebook repeats `check_step3_steering.py` (no chosen noise reproduces the base chunk bit for bit) and a
  2-episode smoke run through the runner before launch (the local GPU was busy).

**Result (2026-10-29): not read.** The shuffled-noise control's action AUC was 0.547 (95% interval 0.532 to
0.562), so its interval excludes 0.5 and the measure is biased on this data; the critic's action AUC was 0.566
(0.549 to 0.583), success AUC 0.930. A local re-run of the analysis on the same files and commit gave 0.570 and
0.557 (not bit-identical across GPUs), with the same decision. Under the protocol, step 4 follows. Records and
checks: `week6/noise_reachability_step3b_kaggle/`.

## Step 4: a weight update aimed at systematic states

Only if steps 1-3 confirm that the noise-space methods leave the systematic states unsolved. A LoRA update
(`vla_core/lora.py`) trained on successful episodes from neighbouring init states, collected by the base
or the step-3 actor, and evaluated on the systematic states. The data source and size are fixed after step 3.

**Hypothesis.** It raises success on the systematic states of the step-3 tasks by at least 10 points without
lowering success on their reachable states by more than 5.

*Design after step 3b, fixed 2026-10-29 before any step-4 code or run (reviewed: arm B's checkpoint is on
Drive; arm C added; 16 evaluation seeds per state; the step-2 harness tolerance).*

**How far the condition holds.** It holds only weakly. No noise-space method solved a systematic episode
(step 2: 0 of 24; step 3: 0 of 15 on task 0), but none raised success clearly on reachable states either
(step 2: +4.7 points, p = 0.30; step 3 was not a test). So steps 2-3 do not show that noise-space methods
*can* gain where step 1 says they could; they only show that they did not reach the systematic states. Step 4
goes ahead on that basis, and the write-up has to say so.

**What changes from the plan above, and why.**

- *Task 0 only.* Step 3 picked tasks 7 and 0, but task 7 has no systematic state (step 1). Task 0 has 5
  (init states 2, 5, 6, 7, 8) and 5 reachable ones (0, 1, 3, 4, 9; 41/80 successes over noise seeds 0-15).
- *No "neighbouring" init states.* The plan never defined a distance between init states, and choosing one
  now would be a free parameter. Training data comes from init states 10-49, as in steps 2-3.
- *Two data sources instead of one, because of an earlier result.* Self-filtered BC on task 6
  (`week6/self_filtered_bc_task6/`, `n_action_steps=1`) cloned the base's own successful episodes with
  this LoRA setup: pooled 46/90 against the base's 45/90, and init state 8, which the base never solved,
  stayed at 0/9. That predicts that the base's own successes do not fix systematic states. So step 4 also
  tests a source of behaviour from outside the base's rollouts: the LIBERO-10 demonstrations, through the
  same LoRA update (arm C) and through the existing continued-training checkpoint (arm B).

**Question.** Can a weight update solve task 0's systematic states, and does that need behaviour from
outside the base policy's own rollouts?

**Arms.**

- *Base:* `lerobot/smolvla_libero@a24f1f3804`, re-run in this harness on every evaluation episode.
- *A, self-filtered LoRA:* `self_filtered_bc/self_filtered_bc.py` with `--n_action_steps 10`, otherwise the
  task-6 settings unchanged (LoRA r16/alpha32 on the action expert's seven projections, 2,000 steps, batch
  16, lr 1e-4, only LoRA trains). Data: the base on task 0, init states 10-49 x collection seeds 0-2 (120
  episodes, soft resets), successful episodes only; init states 45-49 held out for the validation loss.
  Training seeds 0-2.
- *C, demonstration LoRA:* the same training as A (same code, settings, step budget and training seeds), on
  the task-0 demonstrations of `lerobot/libero@a1aaacb7f6` (the data `continued_training/` used) instead of the
  base's rollouts; every fifth demonstration held out for the validation loss. A against C changes only the
  data source, which is the comparison the main claim rests on.
- *B, continued training:* the existing checkpoint of `continued_training/` (the full model, 25,000 more steps
  on the 379 LIBERO-10 demonstrations, one training seed; `week6/continued_training_colab/`), reused as it is.
  It was evaluated only at `n_action_steps=1` (174/300 against 171/300; task 0: 0/30 against 1/30). It
  differs from C in several ways at once (all weights, all ten tasks, 12x the steps, one seed), so it is a
  secondary arm: it shows what a larger demonstration update does, not why.
- *What "outside the base's rollouts" means.* The 33 demonstrations of arms B and C were part of the data the
  base itself was trained on (its loss on them is 0.04, below). So C adds no behaviour the base never saw in
  training; it re-weights the base toward task 0's demonstrated behaviour, against A, which re-weights it
  toward its own successful closed-loop behaviour. "Neither A nor C" is therefore weak evidence about genuinely
  new behaviour, and the write-up says so.

**Evaluation.** Task 0, init states 0-9 x evaluation seeds 16-31 (160 episodes per policy and training seed:
base, 3 x A, 3 x C, B), `n_action_steps=10`, 520 steps, hard resets, the same environment and torch seed per
(seed, init state) for every policy. Seeds 0-15 chose the systematic states, so on them the base is 0 by
selection. Fresh seeds give an unbiased base rate: a state that was 0/16 can succeed by chance.

- Systematic episodes: init states 2, 5, 6, 7, 8 x 16 seeds (80). Reachable: the other 80.
- Exact McNemar per arm and training seed against the base on the same episodes, plus the exact 95% interval
  of the paired difference. Arms A and C are also pooled over their 3 training seeds. The base episodes appear
  once per training seed in that pooling, so the pooled test overstates the evidence (as on task 6); the
  per-seed tests are the primary ones.
- A against C directly: per training seed (same seed, same episodes), exact McNemar on the systematic episodes.

**Hypothesis, per arm.**

- *Systematic:* at least 10 points above the base on the 80 systematic episodes (episodes solved only by the
  arm minus those solved only by the base: at least 8), with paired p < 0.05.
- *Reachable, guard:* on the 80 reachable episodes, a point estimate no more than 5 points below the base
  (at most 4 episodes net), and not significantly below it (paired p >= 0.05). With 80 episodes this guard
  only catches large losses.
- An arm meets the hypothesis in a training seed when both parts hold in that seed; A and C meet it when that
  is so in at least 2 of their 3 training seeds. (*Wording clarified 2026-10-29 before any run, after the code
  review: the first version put "2 of 3 seeds" under the systematic part only; `analyze_step4.py` already
  counted seeds where both parts hold.*)

**Reading the outcome, fixed now.**

- *C meets it, A does not, and C is ahead of A on the systematic episodes (paired p < 0.05 in at least 2 of 3
  seeds):* systematic failures need behaviour the base does not produce; imitating the base's own successes
  with the same update is not enough. Together with steps 2-3, this is the study's main claim.
- *C meets it, A does not, but C is not significantly ahead of A:* consistent with the claim, not a
  demonstration of it; reported as such.
- *A meets it:* contradicts the task-6 result. Re-check the harness and the data first (CLAUDE.md), then it is
  a finding in its own right.
- *Neither A nor C meets it:* at this budget no LoRA update tested solves the systematic states; B is read as
  the larger update. If B also fails, step 4 is a negative result and the study is written up as the step 0-3b
  measurements with that limit stated.
- *An arm fails the guard:* its losses on reachable states are reported as the price of any gain, not hidden
  in the total.

**Checks before running.**

- Harness: the base on task 0, init states 0-9 x seeds 0-2 through this eval path, against step 0's 7/30 at
  `n_action_steps=10` (`week6/noise_reachability_step0_kaggle/`). The noise draws differ, so the episodes are
  not paired. As in step 2, a gap of more than two standard errors of the difference
  (2 x sqrt(2 x 0.233 x 0.767 / 30) x 30 = 6.6 episodes), that is 7 or more episodes either way, means the
  harness is investigated before any arm is read.
- Demonstrations: the task-0 episodes are found by their task string, not by index (LIBERO-10 task 0 is the
  dataset's task index 5: 33 episodes among 0-378, 245-367 frames each); their state and actions
  are in the units the policy uses (checked against `meta/stats.json`, as in `continued_training/`); and the
  base policy's flow-matching loss on demonstration frames is below 0.3 (under 3x its 0.112 on this data at
  the start of continued training), with both images rotated by 180 degrees giving at least twice that
  (`check_step4.py`). *Changed on 2026-10-29 before the check ran:* the first version compared the
  demonstration loss with the loss on the base's own rollouts, but rollout targets span several replans,
  so the two are not comparable; the rollout loss is printed for reference only.
- CPU tests for the step-4 analysis (systematic/reachable split, McNemar, pooling, decision) and the
  demonstration converter, then a mutation check.
- Real model: a fresh LoRA adapter reproduces the base chunk bit for bit at `n_action_steps=10`; arm B's
  checkpoint loads in this harness, applies `n_action_steps=10`, and runs an episode. (It cannot be matched
  episode by episode with its Kaggle evaluation, which ran through lerobot-eval with different noise draws.)
- A smoke run of every stage (2 collection episodes, a few training steps, 1 evaluation episode per policy).

*Checks run so far (2026-10-29, local RTX 4090 shared with another job; `outputs/step4_checks/`, not in git).*

- Demonstrations: the first 2 task-0 demonstrations (dataset episodes 8 and 13) converted through LeRobot's
  loader (pyav): stored actions and states equal the dataset's columns exactly, images pass the exact-uint8
  check, and the image orientation matches a base rollout frame (checked by eye).
- `check_step4.py`: base loss 0.0373 on the 273 demonstration frames (limit 0.3); rotated 1.6947 (45x, limit
  2x); a fresh LoRA reproduces the base chunk bit for bit at `n_action_steps=10` (9 queued actions, max
  difference 0) and nudged LoRA weights change it (0.087). All passed.
- For reference, the base's loss on its own task-0 rollout frames is 1.2335 (2 episodes, 395 frames). The
  review asked whether that comes from replanning or from a recording mismatch, so it was measured: at the
  frames where the base replanned (steps 0, 10, 20, ...), counting only the first 10 target actions (the
  chunk it executed), the loss is 0.0333 on 79 rollout frames, against 0.0444 on 55 demonstration frames under
  the same masking. Rollouts are recorded consistently; the 1.23 comes from targets after the first 10, which
  later replans produced. Arm A therefore trains toward closed-loop sequences the base does not predict as one
  chunk, arm C toward sequences it already fits; that difference is part of what "data source" means here and
  is reported with the result.
- Collection at step 4's settings (`--n_action_steps 10`, task 0, init states 10-11, seed 0): 1 of 2
  succeeded (269 steps, 38 s; the failure ran 520 steps, 65 s).
- Train and eval stages, smoke run on 2 converted demonstrations: 5 training steps (1 demonstration
  trained, 1 held out by `--val_demo_every 2`; 0.5 s per step, 4.2 GB peak GPU memory), then base and LoRA
  on init state 2, seed 16 (both failed; CSVs and provenance written).
- `check_step4.py --b_policy_path` exercised with the base standing in for arm B: the queue check passed
  and "arm B's chunk differs from the base's" failed (max difference 0), as it must for identical weights.
- The notebook's control flow, simulated locally with a fake runner in place of the simulator: a full run
  (checks, harness, collection merge, 6 adapters, 8 x 160 episodes, then `analyze_step4.py`); a stop at the
  deadline during evaluation and a resumed session, after which every evaluation part held exactly its 40
  episodes, none repeated. A harness result outside the tolerance stopped the run.
- Mutation checks (`tools/mutation_check.py`): `analyze_step4.py` 61 of 74 mutants killed; the 13 survivors
  cannot change a decision (an exact McNemar p never equals 0.05, a net of 0 has p = 1 and a net of 1 is never
  significant; report formatting, argparse and JSON details). `demo_episodes.py` (pure functions) 12 of 13,
  then a test for the episode-378 boundary; the train-split changes in `self_filtered_bc.py` 11 of 13, then a
  test for `--val_demo_every 1`.
- Independent review (fresh-context `research-code-reviewer`, 2026-10-29): no blockers. Acted on: the
  rollout-loss question above; T4 training speed and the bf16 backward pass, now measured by a 20-step run in
  the notebook's checks (which also sets the time a training run needs before it may start); the converter
  held every decoded frame in memory (about 15 GB for 33 demonstrations, by arithmetic) and now holds one
  episode at a time (outputs byte-identical, 2.6 GB peak for 2 episodes); the "2 of 3 seeds" wording; the
  interpretation of arm C; the analysis JSON now records the commit and a SHA-256 of every input; the
  notebook clones a pinned commit. Not changed: up to 10 hard-reset episodes per process (FAIL-004's limit of
  3 was seen on WSL2; steps 2, 3 and 3b ran 10 per process on Colab and Kaggle; a crash fails the job loudly).
- Not yet run: arm B's real checkpoint (on Drive; the notebook checks it before anything else), the harness
  check, T4 training speed and the full 33-demonstration conversion on Kaggle.

**Compute (estimates, not measured).** Episode time from step 3b: about 57 s on a T4 with two streams per
GPU, longer for task 0, whose episodes mostly fail and run all 520 steps. Collection: 120 episodes. Training:
6 x 2,000 LoRA steps. Evaluation: 8 x 160 = 1,280 episodes, roughly 5-7 h on Kaggle 2 x T4 at 60-80 s per
episode over 4 streams. Probably two Kaggle sessions; arm B's checkpoint (on Drive) has to be uploaded as a
private Kaggle dataset first.

**Result (Kaggle 2 x T4, 2026-10-29/31, commit `9318dd5`): negative under the rule above.** Neither A nor C meets the
hypothesis in any training seed, and B also fails, so step 4 is a negative result and the study is written up as the
step 0-3b measurements with that limit stated. Of 80 systematic episodes, against 0 for the base: A 1, 2, 3; C 0, 0, 0;
B 2 (best net +3, required +8). Of 80 reachable, against 37: A 48, 38, 47; C 40, 41, 40; B 62. Harness 6/30 against 7.
Exploratory: all 8 systematic successes are on state 6, and arm C's loss started low and did not fall, so C does not
show that demonstrations cannot help. Records and checks: `week6/noise_reachability_step4_kaggle/`.

## Step 5: how deep is a systematic state? (design 2026-10-30)

Steps 2-4 cannot say whether noise can solve a systematic state, because no step tried hard enough: step 1 drew 16
seeds per state, and steps 2 and 3 were not tests of depth (step 3 was not a test at all). Two papers point opposite
ways. arXiv:2610.13943 reports a learned noise actor taking a SmolVLA from 50.6% to 95.8% on LIBERO-10 after about
240,000 rollouts (60 epochs x 4,000; its Table 1, best of 60 evaluations, one seed listed), on the resets it trained
on, so at most 21 of 500 resets failed in its best evaluation; SimpleVLA-RL (ICLR 2026, weights
of OpenVLA-OFT) reports that RL fails at 0% success and barely helps below 5%, per task. Neither reports per state.
Step 5 measures it per state, on task 0, with the VLA's weights unchanged.

**Pilot (before 5a).** On the A100: 5 episodes per process of state 2 (all 520 steps) at 2, 4, 6, 8 processes, measured
as episodes over wall time, model loads included. The run uses the count reached while each step up gains at least 15%. Not results; noise ids
above 9000 keep these episodes apart from the search.

### Step 5a: deep noise search

**Hypothesis.** Written before any 5a episode: the search reaches at least one of the five systematic states. State 6
is the likeliest, an expectation informed by step 4, where weight-updated policies reached it and the base did not
(interim counts, not yet in the repo); that says nothing about noise. If no family reaches a state in 210 episodes, the
one-sided 95% bound on that state's success rate is 1.4% for the equal mix of the three families (4.2% for one family
on its own, and about 2.2% for all five states jointly), and "systematic" stands as: unreached by these noises at this
depth, not unreachable.

**Protocol (fixed before the run).** `lerobot/smolvla_libero` at `a24f1f3804` (a snapshot at that revision is passed to
every stage), `n_action_steps=10`, 520 steps, hard resets, task 0.

- *Families.* `sampled`: the base, a fresh noise per inference. `full`: one fixed 50 x 32 noise used at every
  inference of the episode (the form of "Golden Ticket", arXiv:2603.15757). `repeat`: one fixed 32-vector repeated along
  the chunk, used at every inference (the form of arXiv:2610.13943, whose actor chooses it per inference; this
  search does not). Fixed noises come from their own CPU generator, the same on every machine.
- *Episodes.* Noise ids 0-69 per family on systematic states 2, 5, 6, 7, 8 (210 per state, 1,050). Noise ids 0-34 per
  family on control state 9 (105). Episode seed 1000 + noise id, which overlaps no seed of step 1 (0-15), step 4 (16-31)
  or the harness (0-2). With a fixed noise the environment seed changes nothing once the init state is set
  (`check_step5a.py`), so fixed-noise episodes are deterministic.
- *Confirmation.* Because of that, a rerun would replay a hit. Instead the first 3 hits of each read fixed family on
  each systematic state are run with 4 jittered copies of the noise (jitter seeds 5000-5003, Gaussian std 0.3 in the
  family's form; at most 120 episodes). This asks whether a hit sits in a region of noise or on an isolated point. A
  sampled hit has no noise to perturb and stands as a hit.
- *Harness and control, run first; each stops the run if it fails.* The base on init states 0-9 x seeds 0-2 against
  step 0's 7/30, gap at most 6 (30 episodes, through `eval_noise_selection.py`). Then control state 9: `sampled` under 3
  of 35 stops the run. A fixed family under 3 of 35 is not read, and any hit it has is reported apart: it happened,
  but the family is not used in the classes. At most 1,305 episodes in all, plus the pilot.

**Decision.** Per state: *robust* (a fixed noise succeeds in at least 2 of 4 jittered copies), else *sampled* (a sampled
hit), else *fragile* (only fixed hits, not held up), else *unreached*. A fragile state counts as reached: a success
happened. Overall: no state reached, "unreached at this depth"; 1-2 states, "mixed"; 3 or more, "mostly reachable",
and "systematic" then means rare.

**Post-run validation.** `tools/validate_run.py` expects cross-product layouts, so `analyze_step5a.py` does this
itself: it refuses a missing or repeated episode, more than one commit, a dirty tree, other settings, or more than one
policy path across the provenance records.

**What it cannot show.** A fixed noise across an episode is not a sequence of noises chosen per inference, so
"unreached" here says nothing about a learned actor; that is step 5b. Everything is task 0.

**Result (2026-10-31, `week6/noise_reachability_step5a_colab/`).** "Mostly reachable": all 5 states reached, so the
hypothesis holds and "systematic" means rare. States 6 and 8 are robust; 2, 5 and 7 fragile. Of 350 episodes per
family: `sampled` 0, `full` 5, `repeat` 20. Harness 5/30 against 7; control sampled 8, full 12, repeat 11 of 35. Fixed
noises were chosen after seeing the outcome, so this shows that such noises exist, not that a policy can find them.

### Step 5b: a learned noise actor on held-out states (design 2026-10-31)

Step 5a showed that fixed noises reach all five systematic states, and that they were picked after seeing the outcome.
Step 5b asks whether an actor that never saw those states can find such noises from the observation.

**Hypothesis.** Written before any 5b code: NSL-AWR after arXiv:2610.13943, trained on init states 10-49 only, does not
raise success on the held-out systematic states. In full, it fails the rule below in at least 2 of 3 training seeds,
because AWR learns only from successes, and these states are unlike the states that supply them. Being wrong is the
interesting outcome: it would mean that a noise actor transfers to failures it has never seen solved.

**What a null cannot show.** The budget is about 1,500 rollouts per training seed against about 24,000 per task in that
paper, and no init state of 0-9 is trained on. A null does not bound what such an actor can do with more data or
with these states in training; the paper's own result used its evaluation resets in training.

**Protocol (fixed before the code and the pilot).** `lerobot/smolvla_libero` at `a24f1f3804`, `n_action_steps=10`, 520
steps, hard resets, task 0, VLA frozen.

- *Actor.* From that paper, Appendix B.1: pooled VLA features plus the state as input (`noise_steering.py`'s 960 + 8
  numbers), four hidden layers of 512 with LayerNorm and ReLU, zero-initialised 32-dimensional mean and log-std heads,
  log-std clamped to [-20, 2], unbounded noise. One 32-vector per inference, repeated along the 50 positions.
- *Value model.* Four hidden layers of 512 with ReLU, 16 bins over [0, 1], cross-entropy on two-hot targets (the paper
  gives the bins but not the target form).
- *Update.* Its equation 10: `w = Y min(exp(A / 0.5), 20)`, with log-probabilities averaged over noise dimensions. `Y`
  is episode success. AdamW at 1e-5 (actor) and 2e-5 (value), betas 0.9 and 0.95, weight decay 0.01, gradient-norm
  clip 1.0, batch 2,048, half from successful episodes. Sampling is with replacement.
- *Advantage.* `A = G - V(s)`, with `G = 0.99^(steps to the success decision)` and 0 for a failed episode. The paper does
  not spell out AWR's target. A failed episode's truncated return counts as 0 and has no bootstrap, so `V` is
  a success-probability estimate under the balanced batches; this is a choice of this study.
- *Departure from the paper.* Its 1x ratio would give about 8 actor updates per epoch here, about 300 in all at a learning
  rate of 1e-5. So each epoch has 100 joint updates and 100 value-only updates, what the paper runs per collection
  batch: 3,700 actor updates per seed. This is not tuned: no 5b result changes it.
- *Training.* Init states 10-49, one episode each per epoch (40 episodes), 37 epochs, 1,480 episodes per training seed;
  training seeds 0, 1, 2 in turn. Actor updated between epochs; stochastic rollouts. Replay keeps every episode.
  Episodes of training seed `t`, index `e`: seed 200,000 + 10,000 `t` + `e`.

**Evaluation (init states 0-9 x seeds 16-31, 160 episodes per arm).** A deterministic noise makes an episode deterministic
(`check_step5a.py`), so the actor mean would give the same outcome on all 16 seeds of a state. The primary arm is
therefore the stochastic actor, as the base is stochastic.

- `base`: the frozen policy on the A100, through this path (step 4's base ran on T4s, so it does not pair exactly).
- `actor`: the final actor, sampled, per training seed.
- `prior`: the untrained actor, sampled: N(0, 1) per inference, repeated along the chunk. It separates what learning adds
  from what the repeated form adds, which step 5a says may be large.
- Secondary, one episode per init state (seed 16): `actor_mean` per training seed and `zero` (the untrained mean). These
  are 10 outcomes each, reported and not tested.

At most 5,280 episodes (4,440 + 160 + 160 + 480 + 30 + 10). Estimated at about 16 h and 108 compute units at step 5a's
rate; the pilot replaces this estimate. Same pairing as step 4: same (seed, init state) across arms, exact McNemar.

**Harness and gates, each stops the run.** `base` runs first and must score within 16 of step 4's 37/160 (the 20%
tolerance of the other steps; this count and the 50/120 below are in `week6/noise_reachability_step5b_colab/references/`).
After training seed 0, its success over the last 5 epochs (200 episodes) must be at least
30%, against 41.7% for the base on the same states (50/120, step 4's collection); 30% is about 3 standard errors below
that, so a lower value means that the actor has broken the policy.

**Pilot.** One training epoch of a separate seed (9, not a result), with its update, on the A100, timing both; evaluation
time is estimated from that rate. The run then uses 37 epochs if the estimate fits in 17 h, otherwise the largest
number of epochs that does. That number is written down before training seed 0 starts.

**Decision, per training seed (`analyze_step5b.py`).** As step 4: *meets* if `actor` beats `base` by a net of at least 8 of
the 80 systematic episodes with paired p < 0.05, and the guard on the 80 reachable episodes holds (no more than 4 net
below the base, and not significantly below). *Learned* if `actor` also beats `prior` on the same systematic
episodes by a net of at least 8 with p < 0.05.

- *Meets and learned in at least 2 of 3 seeds:* the hypothesis is rejected: the actor transfers to held-out systematic
  states. Re-check for bugs first (CLAUDE.md), then it is the study's main claim.
- *Meets in at least 2 seeds, not learned in 2:* the repeated form explains the gain, not learning.
- *Otherwise, with `actor` at least 8 net above both `base` and `prior` on reachable episodes (p < 0.05 each) in at least
  2 seeds:* the actor transfers to held-out reachable states and not to systematic ones. The hypothesis stands, and this is the clean form
  of the split between the two kinds of state.
- *Otherwise, training success over the last 5 epochs at least 8 points above the untrained actor's in at least 2 seeds:*
  the actor learned its training states and did not transfer. The untrained actor's rate is epoch 0 of the three seeds
  (120 episodes), so a gain from the repeated form alone does not count here.
- *Otherwise:* the learner did not learn at this budget, so 5b says nothing about transfer.

**Result (Colab, 2026-11-01; `week6/noise_reachability_step5b_colab/`).** No reading on transfer: the learner did not learn
at this budget. Harness: base 43/160 against 37. Systematic /80: base 0, prior 0, actors 2, 2, 5 (nets +2, +2, +5; none
meets). Reachable /80: base 43, prior 46, actors 56, 48, 47. Training success over the last 5 epochs against the untrained
actor's 37.5%: 48.0, 40.0, 42.5, so 1 of 3 seeds reaches the 8 points required. The session was lost at 97 of 111 epochs and
resumed; the episodes repeated at the seam came out the same.

## Step 6: do the labels and arm B's uneven gain hold beyond task 0? (design 2026-10-31)

Steps 4 and 5a rest on task 0 and five of its states, with one checkpoint for arm B. Step 1's labels on the other weak
tasks were never checked on fresh seeds. This step needs no training: the base and arm B's checkpoint (step 4's, same
SHA-256) on tasks 4, 6, 7, 8 x init states 0-9 x seeds 16-31, `n_action_steps=10`, through step 4's evaluation path
(`self_filtered_bc.py --stage eval`): 2 policies x 640 episodes. Task 0's base and B come from step 4's files, same
protocol. Step 4 is why the claim is tested here: this design was written after seeing task 0, so task 0 is not
out-of-sample and the primary test leaves it out.

**Groups, from the base on seeds 0-15 only (step 1; fixed before any new episode).** *Systematic:* 0 of 16. *Low
reachable:* 1 to 8 of 16, states with room to gain, so a ceiling cannot explain a difference. States above 8 of 16 are
in no group. Successes of 16 per init state 0-9:

| Task | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Systematic | Low reachable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 13 | 4 | 0 | 16 | 16 | 5 | 1 | 8 | 5 | 11 | 2 | 1, 5, 6, 7, 8 |
| 6 | 7 | 5 | 15 | 9 | 9 | 16 | 12 | 16 | 0 | 8 | 8 | 0, 1, 9 |
| 7 | 8 | 16 | 3 | 6 | 7 | 1 | 13 | 16 | 4 | 16 | none | no test |
| 8 | 11 | 8 | 2 | 1 | 0 | 10 | 14 | 13 | 5 | 6 | 4 | 1, 2, 3, 8, 9 |

**Hypotheses, each with its rule (`analyze_step6.py`).** A state's *gain* is (B successes - base successes) / 16 on seeds
16-31, the same episodes for both.

- *Labels hold:* the base solves at most 4 of the 48 episodes on the 3 systematic states of tasks 4, 6, 8, and at most 2
  of 16 on any one of them. This cannot exclude rates near 10%; the report gives the exact interval and each state's count.
- *Informative:* B's mean gain on the 13 low reachable states of those tasks is at least 0.10. If not, B has too
  little effect there to compare states.
- *Uneven gain:* `D`, the mean over tasks 4, 6, 8 of (mean gain of the task's low reachable states minus its systematic
  state's gain), is at least 0.10, with one-sided exact stratified permutation p < 0.05. Within each task, every choice
  of which state plays the systematic one is enumerated (6 x 4 x 6 = 144 assignments), so states are the unit and a task's
  overall gain cannot produce `D`; ties count against the hypothesis. The smallest possible p is 1/144. The report also
  gives each task's gap and a 95% bootstrap interval on `D` (seeds resampled within state, paired; states fixed, so it
  shows episode noise only).

**Reading, fixed now, in this order.**

- *Labels fail:* the two classes do not carry beyond task 0. The paper reports per-state rates, not classes.
- *Not informative:* B's gain on the low reachable states was too small to compare states; nothing is read about
  unevenness.
- *Labels hold, uneven gain holds:* gain is smaller on the systematic states on tasks not used to form the claim, with one
  B checkpoint. This does not show a separate class: on a probability scale a uniform log-odds lift also shrinks at the
  floor, and 48 episodes per arm cannot separate the two. The log-odds `D` below is the fixed check on this.
- *Labels hold, informative, uneven gain missing:* not replicated at this size. It is not evidence that the unevenness
  is absent beyond task 0; see the power below.

*Changed after the review, before any episode ran (2026-10-31):* the per-state limit on the labels, the intervals, the
log-odds secondary, and the wording of the three readings, which claimed more than this size allows.

**Power (model-based estimates, `calibration/step6_power.py`, output in `week6/noise_reachability_step6_kaggle/`).** Rates of the states are drawn from their seeds 0-15 counts, 20,000 simulations per row, on the rule above. A true class
effect (low reachable + x, systematic + 0) passes `D` given that the labels hold and B is informative with probability
0.39 at x = 0.15, 0.64 at 0.20 and 0.96 at 0.30. A uniform log-odds lift with no classes passes with probability 0.42 at
+1 and 0.67 at +1.5, which is why a pass is not read as a class. The informative check passes half the time at a true
gain of 0.10. The pooled labels rule passes with probability 0.91, 0.47 and 0.13 at true rates of 5%, 10% and 15%.


Secondary, not part of the rule: the same `D` with task 0 included; the same `D` on the log-odds scale ((successes + 0.5) /
(failures + 0.5), same assignments); Spearman correlation across all 50 states between
the rate on seeds 0-15 and the gain; each task's B against base by exact McNemar. These 50 states carry their per-state
table in the JSON report for a figure. Limits: 3 systematic states, one B checkpoint, and four tasks chosen in step 1 as
the weakest. B's task-level results on these tasks at `n_action_steps=1`, seeds 0-2, existed before this design
(`week6/continued_training_kaggle/`), so the design is not blind to them.

**Harness, stops the run.** The base runs first, then B. Per task, the base on seeds 16-31 must be within 18 of 160 of
its seeds 0-15 count (79, 97, 90, 70 for tasks 4, 6, 7, 8): 2 standard errors of a difference at p = 0.5, 2 x sqrt(2 x
0.25 / 160) x 160 = 17.9. Step 4 passed the same path on task 0 (37 against 41). B's checkpoint must match step 4's
SHA-256 `b75872e158799eb4`.

Same protocol on both sides: same tasks, states, seeds, horizon, control and code path. **Compute (estimate).** 1,280
episodes at step 4's 60-80 s per episode over 4 streams: about 6 h, one Kaggle session, probably less because these
tasks fail less often.

**Result (Kaggle, 2026-11-01; `week6/noise_reachability_step6_kaggle/`).** The labels hold: the base solved 1 of 48
episodes on the systematic states (95% interval 0.1-11.1%). Not informative: B's mean gain on the 13 low reachable states
was -0.067, against the 0.10 required, so nothing is read about unevenness. B against base over the four tasks: 341 to
326 of 640, with +14, -9, +21, -11 per task. Exploratory: B reached 6 of 16 on task 4 state 2, 0 of 32 for the base.

## Step 7: does deep noise reach systematic states beyond task 0? (design 2026-11-01)

Step 5a is the study's most unusual result: all 5 systematic states of task 0 were reached by fixed noises, none by
sampled noise. It rests on one task, and on hits picked from the same episodes they are counted on. This step asks the
same question on the 3 systematic states of step 6, whose labels held on fresh seeds: task 4 state 2, task 6 state 8,
task 8 state 4. Step 6 is why these states: they were fixed before this design, by seeds 0-15. No training.

**Hypothesis.** Written before any step-7 episode: pooled over the 3 states, the fixed `repeat` noise succeeds more often
than sampled noise, with `repeat` hits on at least 2 of the 3 states. Step 5a's rate (5.7%, 20/350) is the expectation; the
rule passes well below it, so a pass does not confirm that rate.

**Protocol (fixed before the run).** As step 5a through `deep_noise_search.py`: `lerobot/smolvla_libero` at `a24f1f3804`,
`n_action_steps=10`, 520 steps, hard resets, families `sampled`, `full`, `repeat`, the same noises by id as step 5a.

- *Episodes.* Noise ids 0-69 per family on each of the 3 states (210 per state, 630). Episode seed 1000 + noise id, as in
  step 5a, which overlaps no seed of steps 0, 1, 4 or 6 on these tasks.
- *Control, one per task, ids 0-34 per family (315).* The state of the task's low reachable group (step 6) whose base
  count on seeds 0-31 is closest to one third, 10.67 of 32, ties to the lower state: task 4 state 5 (9), task 6 state 0
  (11), task 8 state 8 (10). Step 5a's control ran near that rate. The rule uses seeds 16-31 as well, so it is chosen after
  those results; these states are controls only and enter no test.
- *Confirmation.* As step 5a: the first 3 hits of each read fixed family on each state, with jitter seeds 5000-5003, Gaussian
  std 0.3 (at most 72 episodes).
- *Harness, first, stops the run.* Per task, the base on init states 0-9 x seeds 0-2 through `eval_noise_selection.py`
  against step 0's count (14, 20, 15 of 30 for tasks 4, 6, 8), gap at most 6, step 5a's limit (90 episodes).
- *Control gate, stops the run.* `sampled` under 3 of 35 on any task's control. A fixed family under 3 of 35 on a task is
  not read on that task, and any hit it has there is reported apart.

At most 1,107 episodes.

**Rules (`analyze_step7.py`).**

- *Rate.* Pooled over the states of the tasks where `repeat` is read: `repeat` against `sampled`, one-sided Fisher exact
  on episodes, p < 0.05. The two have the same episode count; with all 3 tasks read that is 210 each, and `repeat` needs 5
  hits if `sampled` has 0, 7 if 1, 9 if 2. Only `repeat` is tested, because step 5a is what predicts it; `full` is reported.
- *Spread.* States with at least one `repeat` hit, of the states where it is read: at least 2 of 3. A `sampled` hit on a
  state does not affect this: the rate rule carries the comparison with sampling.
- *Reached.* Per state, step 5a's classes: robust, sampled, fragile, unreached. Reported, with each state's fixed-only
  status (a read fixed family hit it and `sampled` did not), and not part of the reading.

The report gives exact 95% intervals on both pooled rates and the number of distinct `repeat` noises that hit: noises are
reused across states, so 5 hits may be fewer than 5 noises.

**Reading, fixed now, in this order.**

- *A harness or a sampled control failed:* not read.
- *No fixed family read on any task:* not read.
- *Rate passes, spread at least 2:* the result extends beyond task 0: pooled over these 3 states, `repeat` noise succeeds
  more often than sampled noise, and it does so on more than one state.
- *Rate passes, spread under 2:* a higher rate, concentrated on too few states to call general.
- *Rate fails, some state reached by a fixed family:* existence only. Hits happened, at a rate not shown above sampling.
- *No state reached by a fixed family:* unreached at this depth. Step 5a's result stays a result about task 0.

*Changed after the review, before any step-7 episode ran (2026-11-01):* the first design required at least 2 "fixed-only"
states, so one sampled hit could change the reading however many `repeat` hits a state had, and one `full` hit could count
towards a claim about `repeat`. Spread replaces it. Also added: the second "not read" branch, intervals, distinct noises.

**Power (exact, assuming independent episodes; `calibration/step7_power.py`, output in
`week6/noise_reachability_step7_kaggle/`).** Step 6 is the only unbiased estimate of `sampled` on these states: 1 of 48, or
2.1%; on seeds 0-31, 1 of 96. With the same true `repeat` rate of 5.7% on each state, the rule with spread passes with
probability 0.82 if `sampled` is 1% and 0.54 if 2%; at a true `repeat` rate of 3%, 0.28 and 0.09. With step 5a's uneven
rates (1, 1, 7, 3, 8 of 70) over its subsets of 3 states, 0.73 and 0.52. So a miss says little: if `sampled` is near 2% it barely
rules out even step 5a's rate. At equal true rates of 1% and 2% the rule passes with probability 0.009 and 0.020.

**Task 8's scene is not fixed by its init state (found in the smoke run, before any step-7 episode).** On task 8 the stove
is a fixture placed when the simulator is rebuilt, and the init state does not restore it: between resets with the same
init state its position changed by 0.012 and 0.018 m in two comparisons, also with the same seed and every generator seeded.
No body moved on tasks 0, 4, 6 or 7 at state 4 (`week6/noise_reachability_step7_kaggle/fixture_check.txt`, 2 comparisons per task). So on task 8 a fixed-noise
episode is not deterministic, `check_step5a.py` fails its environment-seed check there, and the notebook runs it with
`--scene_varies`. Task 8 stays in the rules: `repeat` and `sampled` meet the same stove variation, so the rate
comparison is fair, but a task-8 hit may owe something to the stove. The report also gives the rate on tasks 4 and 6 alone
(140 episodes each), as a secondary: `repeat` needs 5 hits there if `sampled` has 0. Step 1 and 6's task-8 counts ran the same
way, so "init state" on task 8 means a family of scenes.

The same smoke run saw 3 search outcomes at noise id 0, which are part of the protocol's episodes and were not chosen by
this design: `repeat` on 4/2 failed, `sampled` on 6/8 failed, `full` on 8/4 succeeded in 373 steps. They will run again
on Kaggle and those runs are what count. Nothing above changed because of them.

**What it cannot show.** As in step 5a, a noise is picked after seeing the outcome, so this shows that such noises exist,
not that a policy can find them. Noises are the same ids as step 5a, so overlap of hits between tasks can be looked at, as
exploration only. The Fisher test treats episodes as independent, but the 210 `repeat` episodes are 70 noises reused on 3 states, so
it is valid for these 3 states and says nothing about other states. Three states on three tasks, with one checkpoint. Task 4 state 2 also moved under arm B in step 6 (exploratory, 6
of 16): a report of both on that state stays exploratory.

**Compute (estimate).** 1,107 episodes on Kaggle 2 x T4 in 4 streams. Step 6 took 16.2 s per episode at a mean of 396 steps,
so about 21 s at 520 steps: about 6.5 h, one session.

**Result (Kaggle, 2026-11-02; `week6/noise_reachability_step7_kaggle/`).** Existence only: hits happened, but `repeat` 16 of
210 against `sampled` 10 of 210 did not pass (p 0.156), and without task 8 it was 6 against 6 of 140. Exploratory: `sampled`
solved 4/2 and 8/4, so with base seeds 0-31 they stand at 6/102 and 5/102, and on them "systematic" means rare, unlike task
0's 0 of 350. The observed `sampled` rate, 4.8%, is above the 1-2% the power table assumed, so the test had less power than
stated. Only 6/8 kept task 0's pattern: 0/102 sampled, 3/70 `repeat`, 5 of 12 jittered, one state picked after seeing the data.

## Step 8: does fixed noise beat sampling on states that resist sampling? (design 2026-11-02)

Step 7 raised two questions it could not answer. Task 6 state 8 kept task 0's pattern, but it was picked after seeing the
data. And a label of 0 of 32 turned out to cover states that sampling solves at about 5%, so a test on such states mixes
rare states with resistant ones. This step tests 6/8 on fresh noises, and tests states that were never labelled or searched,
with far more sampled episodes than any label so far. LIBERO has 50 init states per task (confirmed locally on tasks 0, 4, 6,
7, 8). Labels and deep searches used only states 0-9. States 10-49 are not unused: steps 2, 3, 3b, 4 and 5b collected or
trained on them. The frozen base was never trained on them by this study, but arm B and the learned actors were, so those
checkpoints are not read on these states here. No training.

**Hypothesis.** Written before any step-8 episode. On 6/8, `repeat` noise succeeds more often than sampled noise; expected
about 4.3% (step 7, 3 of 70) against under 1%. On unlabelled states that fail 32 of 32 sampled episodes, the same holds, pooled:
expected about the same rates. This is a claim about the `repeat` family against the `sampled` family. It does not say that
any one chosen noise is good, or that a policy could find one.

**Protocol (fixed before the run).** As step 7 through `deep_noise_search.py`: `lerobot/smolvla_libero` at `a24f1f3804`,
`n_action_steps=10`, 520 steps, hard resets. Families `sampled` and `repeat` only: `full` is dropped because no rule uses it and
the episodes go to the tests. Tasks 0, 4, 6, 7. Task 8 is excluded because its stove is not fixed by the init state (FAIL-010).

- *Harness, first, stops the run.* Per task, the base on init states 0-9 x seeds 0-2 against step 0's count (7, 14, 20, 18 of 30
  for tasks 0, 4, 6, 7), gap at most 6 (120 episodes).
- *Control gate, stops the run.* Each task's control state from steps 5a and 7, and for task 7 the state closest to one third
  on seeds 0-31: 0/9, 4/5, 6/0, 7/4. Noise ids 35-69, new on the states steps 5a and 7 ran, both families (280 episodes).
  `sampled` under 3 of 35 on any control stops the run; `repeat` under 3 of 35 on a task drops that task's states from the
  screen's second part and from the tests, so if that task is 6, test 1 does not run.
- *Test 1, 6/8.* Noise ids 100-399, 300 episodes each of `sampled` and `repeat` (600).
- *Screen, unlabelled states.* States 10-29 of tasks 0, 4, 6 (60 states), `sampled`, ids 400-407 (480 episodes). States with 0 of 8
  go on to ids 408-431, at most 20 states (480 episodes), taken in rounds over tasks 0, 4, 6 with the lowest state first. Task 7
  skips the first part: its states 33, 38 and 47 run ids 400-431 directly (96 episodes). They are the only task-7 states among
  10-49 with 0 hits in step 3b's base rollouts (0 of 19, 23, 24, soft resets), and no state in 10-29 has fewer than 3 hits, so a
  screen of 10-29 would likely leave task 7 out. Those step-3b episodes do not count towards eligibility.
  States with 0 of 32 are *eligible*, the study's usual label on the same episode count.
- *Selection.* Up to 4 eligible states, taken in the same rounds. This uses no outcome beyond eligibility. Fewer than 2
  eligible states: test 2 is not run. Each state's scene, 6/8's included, is checked before its test (`check_scene.py`): one noise
  (id 3000, in no test) runs twice for 120 steps from the state with different environment seeds, and no body pose may differ by
  more than 1e-6 between the two scenes, FAIL-010's measure. Outcomes could not show this, because a failed episode ends at step 520
  whatever the scene. Action differences are recorded but do not decide, so a last-bit GPU difference cannot change which states
  are tested. These short runs are not counted. An eligible state that fails is replaced by the next one; if 6/8 fails, test 1
  does not run, and the report says why.
- *Test 2, unlabelled states.* The i-th selected state (i = 0-3) has noise ids 1000 + 150i to 1149 + 150i, 150 episodes each of `sampled`
  and `repeat` (up to 1,200). The screen's episodes are not counted, because those states were picked for failing them; a
  fresh `sampled` count removes that bias.
- *Confirmation.* As step 7: the first 3 `repeat` hits on each tested state, jitter seeds 5000-5003, std 0.3 (at most 60).

Episode seed is 1000 + noise id. Every tested state has its own noise ids, so unlike step 7 the pooled episodes are
independent. At most 3,316 episodes.

**Rules.** Two tests, each a one-sided Fisher exact test of `repeat` against `sampled`, Holm-corrected at 0.05: the smaller p must
be under 0.025 and then the other under 0.05.

- *Test 1:* 6/8, 300 against 300. If only one of the two tests runs, it needs p under 0.05.
- *Test 2:* pooled over the selected states read, up to 600 against 600.

**Reported, not part of the reading.** Per state: both counts with exact 95% intervals. Sampled depth: how many tested states stay
at 0 hits; 0 of 300 on 6/8 would put a one-sided 95% bound under 1%. How well the label predicts: the pooled `sampled` rate on
eligible states, and how many of them were hit. `repeat` hits by distinct noise and jittered successes, which bear on
whether a good noise has good neighbours. The count of eligible states, which is a count over the screened states only.

**Reading, fixed now, in this order.**

- *A harness or a sampled control failed, or neither test ran:* not read.
- *Both tests pass:* fixed noise beats sampling on resistant states beyond task 0, on a state and on unlabelled states chosen in
  advance.
- *Test 1 passes, test 2 fails:* 6/8 is confirmed, but the pattern did not appear on unlabelled states.
- *Test 2 passes, test 1 fails:* the pattern holds on unlabelled states, and step 7's result on 6/8 did not replicate.
- *Test 2 not run, test 1 passes:* 6/8 is confirmed; too few resistant states to test anything else.
- *Test 1 not run, test 2 passes:* the pattern holds on unlabelled states; 6/8 was not tested.
- *Otherwise:* not shown. Claim 2 stays a result about task 0.

**Power (exact, independent episodes; `calibration/step8_power.py`, output in `week6/noise_reachability_step8_kaggle/`).** Written
as true `sampled`, true `repeat`, power at 0.025 and 0.05. Test 1: 0.5%, 4.3%, 0.86, 0.92; 1%, 4.3%, 0.66, 0.77; 2%, 4.3%, 0.29,
0.40. Test 2 with 4 states: 0.5%, 4.3%, 1.00, 1.00; 1%, 4.3%, 0.95, 0.97; 2%, 4.3%, 0.58, 0.69; step 7's own rates (4.8%, 7.6%), 0.48,
0.60. So the design is good if eligible states are truly resistant, and weak if they are only rare as step 7's were. False pass at
equal rates stays under 0.05 (0.015-0.03 at 1%, 0.03-0.04 at 5%). With 2 eligible states test 2 has 300 against 300, as in test 1's row.
A true rate on a state of 5% passes the 0 of 32 screen with probability 0.19, so some eligible states will be rare, not resistant.
On tasks 0, 4 and 6, 7 of the 30 states 0-9 are at 0 of 32, so about 14 of 60 are expected there (estimate), and task 7 has 3
candidates.

These figures assume task 6's `repeat` control passes. At step 7's rate on 6/0, 5 of 35, it fails with probability about 0.11
(estimate), which would drop test 1 and task 6's states. The threshold stays at step 5a's 3 of 35.

**What it cannot show.** Three weak spots remain. One checkpoint. `repeat` against `sampled` compares two families, so a pass does
not show that a good noise can be found. The screened states are not a random sample of hard states: the selection takes what the rounds
give, and task-level differences may decide the pooled result, so the report gives each state's counts.

**Compute (estimate).** At step 7's rate (1,095 episodes in 6.0 h, 19.7 s each), 3,316 episodes take about 18.1 h: two Kaggle
sessions, with the second resuming. The screen ends in the first session, so eligibility is known early.

**Result (Kaggle, 2026-11-02/03; `week6/noise_reachability_step8_kaggle/`).** Both tests pass: fixed noise beats sampling on
resistant states beyond task 0, on a state and on unlabelled states chosen in advance. Test 1, 6/8: `repeat` 10 of 300 against
`sampled` 2 of 300, p 0.0184. Test 2, 0/11, 4/11, 6/12 and 7/33 pooled: 38 of 600 against 1 of 600, p 4.1e-11. Holm passes both.
Exploratory: 7/33 gives 25 of the 38 hits, and without it test 2 is 13/450 against 1/450 (p 0.00085); 0/11 and 4/11 alone are 3
against 0. On the easy control states `repeat` is no better than `sampled` (43 against 49 of 140), so the result is about states
that resist sampling, not a better policy. Jittered successes 22 of 60.

## Step 9: does a noise that solved one state help on other states of its task? (design 2026-11-03)

Step 8 shows that fixed noises reach resistant states, but each hit was found by trying noises on that state. A method
needs the converse: a noise found on some states that works on new ones. The jittered replays do not answer this; they
perturb the noise, not the state. Step 5a's files give a hint: its five task-0 states share noise ids 0-69, and `repeat`
hits recur on a second state 4 times against 1.97 expected with ids shuffled within state (p 0.12, exploratory;
noise 30 hit states 5, 6 and 7; `week6/noise_reachability_step9_kaggle/step5a_recurrence.py`). This step tests it on states no hit was found on. No training.

**Hypothesis.** Written before any step-9 episode. On resistant states held out from every earlier search, `repeat`
noises that succeeded on other resistant states of the same task succeed more often than fresh `repeat` noises; expected
at least twice as often. A pass says retrieving past hits is worth building into a method. It does not say a retrieved
noise beats sampling on easy states, where step 8 found it does not.

**Protocol (fixed before the run).** As step 8 through `deep_noise_search.py`: `lerobot/smolvla_libero` at `a24f1f3804`,
`n_action_steps=10`, 520 steps, hard resets, family `repeat` only. A noise id gives the same noise on every task and state
(`make_noise`), so a library is a list of ids.

- *Harness, first, stops the run.* As step 8: base on init states 0-9 x seeds 0-2 per task against 7, 14, 20, 18 of 30,
  gap at most 6 (120 episodes).
- *Held-out states.* The eight eligible states step 8 did not test, all at 0 of 32 `sampled`: 0/14, 0/27, 4/18, 4/26,
  6/14, 6/20, 7/38, 7/47. Each is scene-checked first (`check_scene.py`, as step 8); a state that fails is dropped, not
  replaced, and its task's other state stays.
- *Library, per task: every `repeat` hit of an earlier step on a state labelled systematic or eligible.* Task 0, 20 ids:
  1, 6, 10, 12, 15, 23, 30, 35, 38, 41, 44, 46, 53, 55, 57, 60, 62 (step 5a, states 2, 5, 6, 7, 8), 1055, 1130, 1148
  (step 8, 0/11). Task 4, 6 ids: 23, 27, 49 (step 7, 4/2), 1239, 1276, 1286 (step 8, 4/11). Task 6, 20 ids: 30, 42, 69
  (step 7, 6/8), 125, 150, 164, 167, 190, 256, 293, 313, 350, 381 (step 8, 6/8), 1324, 1334, 1356, 1368, 1389, 1396, 1439
  (step 8, 6/12). Task 7, 25 ids (step 8, 7/33): 1459, 1467, 1473, 1483, 1484, 1492, 1509, 1510, 1518, 1519,
  1522, 1536, 1538, 1540, 1545, 1548, 1557, 1561, 1562, 1567, 1581, 1586, 1595, 1596, 1599. Control-state hits are left out: those states
  are easy.
- *Random.* Noise ids 6000-6049, new to every step, the same 50 on every held-out state.
- Every library and random id runs once on each held-out state of its task: 2 x (71 + 200) = 542 episodes. Episode seed
  1000 + noise id, as before; with a fixed noise the seed changes nothing once the state is set.

At most 662 episodes.

**Rule.** One test, one-sided, at 0.05. The statistic is the library's successes over the states read. Its p value comes
from relabelling noise ids as library or random within each task, a noise's successes summed over its task's states
read, so its outcomes on the two states stay together. The p value is exact: every relabelling is counted, by subset
sums within a task convolved across tasks (`analyze_step9.py`; *changed 2026-11-03 before any step-9 episode from
100,000 random permutations, which estimate the same number*). A noise that works on
one state and so on the other cannot inflate the test.

**Reported, not part of the reading.** Per state, library and random successes of their ids with exact 95% intervals;
per task, which library ids hit and on which earlier state they were found; the pooled one-sided Fisher p as a
cross-check; library ids that hit both held-out states.

**Reading, fixed now.**

- *The harness failed, or no held-out state passed the scene check:* not read.
- *p under 0.05:* hit noises carry over to other resistant states of their task; a retrieval method is worth building.
- *Otherwise:* not shown; no carry-over found. The test had about 0.25-0.55 power for the hypothesised 2x gain (below), so
  this does not show that a hit noise is specific to its state.

**Power (`calibration/step9_power.py`, output in `week6/noise_reachability_step9_kaggle/step9_power.txt`).** Simulated
with the exact test, 2,000 runs per row, outcomes independent per noise and state, written as random rate, library rate
as a multiple of it, power. At 5%: 1.5x 0.22, 2x 0.55, 3x 0.955. At 10%: 1.5x 0.39, 2x 0.84, 3x 1.00. At 2%: 2x 0.25,
3x 0.60. False pass at equal rates 0.023-0.035 (`step9_power.py --sims 2000 --seed 0`). So the test finds a large carry-over and can miss a small one; step 8's `repeat` rate on its four fresh
states was 6.3% (38/600). The library sets the size: more episodes on the random side would add little.

**What it cannot show.** The library is chosen on outcomes, but on other states, so the held-out states are clean. One
checkpoint, two held-out states per task. A pass does not show transfer across tasks, nor that a library helps on states
that do not resist sampling.

**Compute (estimate).** At step 8's rate (3,172 episodes over 16.2 h of provenance records), 662 episodes take about
3.4 h, one Kaggle session.

**Result (Kaggle, 2026-11-03; `week6/noise_reachability_step9_kaggle/`).** Not shown, no carry-over found: the library
hit 10 of 142 against 23 of 400 for fresh ids, exact permutation p 0.408. Exploratory, and opposite by task: on 0/14 the
library hit 8 of 20 against 4 of 50 (all eight are step 5a ids, found on states 6-8), while on task 7 the 25 noises that
solved 7/33 hit 0 of 50 on 7/38 and 7/47 against 13 of 100 for fresh ids. Tasks 0, 4 and 6 pooled are 10/92 against
10/300 (p 0.0072, descriptive). So a noise's success looks tied to the pair of states, not to the task; a retrieval
method would need to match states, not tasks. Fresh `repeat` ids solving 13 of 100 on two states at 0 of 32 `sampled`
matches step 8.

## Step 10: can constant-noise successes be learned into the weights? (design 2026-11-03)

Learning from a policy's own sampled successes stalls on states where it never succeeds: self-filtered BC on task 6 left
a never-solved state at 0/9 (`week6/self_filtered_bc_task6/`), and step 4's arm A, the same LoRA update on the base's own
successes from task-0 states 10-49, solved 1, 2, 3 of 80 systematic episodes (8 required). Steps 5a and 8 show that a
noise held fixed for the episode does succeed on such states. This step closes the loop once: it trains the same LoRA
update on those constant-noise successes and asks whether the policy, with its ordinary sampled noise, then solves the
states. It is one round of filtered behaviour cloning (expert iteration), not online RL. No step-10 episode has run.

**Hypothesis.** On the resistant states it is trained on, the LoRA trained on constant-noise successes (arm N) succeeds
with sampled noise in at least 10% of fresh episodes, where the base is near 0% (0 of 350 sampled on task 0's five
systematic states in step 5a; 0 of 182 on 7/33 in step 8; 2 of 370 on 6/8 in steps 7 and 8). On task 0 it beats arm A, the same
update on the base's own sampled successes.

**Protocol (fixed before the run).** `lerobot/smolvla_libero` at `a24f1f3804`, `n_action_steps=10`, 520 steps. Tasks 0,
6 and 7, the tasks with at least 20 constant-noise successes on resistant states (task 4 has 5).

- *Harness, first, stops the run.* As step 8: base on init states 0-9 x seeds 0-2 against 7, 20 and 18 of 30, gap at
  most 6 (90 episodes).
- *Arm N's data, recorded by replay.* Every successful fixed-noise episode already found on a resistant state is
  replayed with `deep_noise_search.py --record_dir` (same family, noise id, jitter seed and init state). A fixed noise
  makes an episode deterministic on one machine, not across GPUs: noise 1459 on 7/33 took 327 steps on Kaggle and 307
  on a local GPU, the same with and without recording, and its jitter seed 5000 took 257 and 358, all successes. So arm
  N trains on what these noises do on Kaggle's T4s, and task 0's replays come from step 5a's A100. The report gives,
  per task, how many replays succeeded again and how many took the original's number of steps. Launch check, not a result: 12
  of step 5a's task-0 `repeat` hits (A100) replayed on a local RTX 4090 succeeded 8 times, 1 in the original's number of
  steps (`week6/noise_reachability_step10_kaggle/replay_check.txt`). At that rate task 0 keeps about 37 of 56 on a T4
  (an estimate, wide with 12 episodes), above the 20 needed. Task 0: 56 episodes on states 2, 5, 6, 7, 8 (step 5a, `full` and `repeat`, jittered copies
  included) and 11 (step 8). Task 6: 33 on 6/8 (steps 7 and 8) and 6/12 (step 8). Task 7: 33 on 7/33 (step 8). The list
  is read from the committed result files (`analyze_step10.py`). A replay that fails is not trained on; the count is
  reported.
- *Arm A's data, as step 4.* The base on task 0, init states 10-49 x seeds 0-2, soft resets (120 episodes); successes
  train, states 45-49 give the validation loss. Step 4's episodes and adapters were not kept, so A is re-run. A's
  collection states include 11, 14 and 27, so A is read only on states 0-9.
- *Training.* `self_filtered_bc.py --stage train`, step 4's settings unchanged (LoRA r16/alpha32 on the action expert's
  seven projections, 2,000 steps, batch 16, lr 1e-4, `--selection success`). Arm N: per task, training seeds 0-2, no
  validation states (9 adapters). Arm A: task 0, training seeds 0-2 (3 adapters). A training run starts only if the
  session has time to finish it; an unfinished one restarts from scratch.
- *Evaluation, sampled noise, hard resets* (`self_filtered_bc.py --stage eval`, as step 4). Task 0: init states 0-9, 11,
  14, 27 x seeds 16-31 (208 per policy; states 0-9 x seeds 16-31 are step 4's evaluation episodes). Task 6: states 0, 8,
  12, 14, 20 x seeds 16-47 (160). Task 7: states 4, 33, 38, 47 x seeds 16-47 (128). Policies: base and N0-N2 on every
  task, A0-A2 on task 0. States by role: *trained* (0: 2, 5, 6, 7, 8, 11; 6: 8, 12; 7: 33), *held out* (step 8's
  untested eligible states: 0/14, 0/27, 6/14, 6/20, 7/38, 7/47), *easy* (0: 0, 1, 3, 4, 9; 6: 0; 7: 4).

At most 90 + 122 + 120 + 2,608 = 2,940 episodes and 12 adapters.

**Rules, in order (test 2 is read only if test 1 passes, so the family-wise error stays at 0.05).** McNemar tests are
exact and one-sided: with b episodes won only by the first policy and c only by the second, p = P(X >= b), X ~ Bin(b + c,
1/2).

- *Test 1, learned.* Per training seed i, N_i against base on the trained states of the tasks read (6 x 16 + 2 x 32 + 32
  = 192 paired episodes with all three). Passes if p < 0.05 for at least 2 of the 3 seeds. A pass needs only about 5 more
  wins than the base, about 3% of 192, so it shows learning, not the hypothesised 10%; the rates are reported beside it.
- *Test 2, beyond its own successes.* Task 0, states 2, 5, 6, 7, 8 x seeds 16-31: N_i against A_i paired by episode,
  pooled over i = 0-2 (240 pairs), p < 0.05. Not run if task 0 is not read.

**Reported, not part of the reading.** Per state and policy, successes with exact intervals; N against base on the
held-out states (generalisation) and the easy states (harm), and A against base, per seed; replay successes per task.

**Reading, fixed now.**

- *The harness failed:* not read. *Fewer than 20 replays succeeded on a task:* that task is left out of the tests.
- *Tests 1 and 2 pass:* constant-noise successes make resistant states learnable, beyond what the policy's own
  successes give.
- *Test 1 passes, test 2 fails or is not run:* learnable, but not shown better than training on its own successes.
- *Test 1 fails:* not shown; one round of filtered BC on constant-noise successes did not make these states solvable by
  sampling.

**Power (`calibration/step10_power.py`, output in `week6/noise_reachability_step10_kaggle/step10_power.txt`; an
estimate).** Test 1, outcomes independent, 4,000 runs per value. Base at 0%: N at 2% passes with probability 0.26, 3%
0.77, 5% 0.997, 10% 1.00. Base at 0.5%: 2% 0.11, 3% 0.41, 5% 0.89, 10% 1.00. At equal rates of 0.5%: 0.000.

**What it cannot show.** Trained states are evaluated with fresh noise but the same scenes, so a pass on them can be
memorisation of one scene's motion; the held-out states are reported for that reason, not tested. One checkpoint, three
tasks, one round.

**Compute (estimate).** Step 4's adapters trained at 5.0 s per step on a T4: about 2.8 h each, two at a time on the two
T4s. At step 8's rate about 196 episodes per hour. First session (this week, at most 9 h): harness, replays, A's
collection (about 1.7 h), then A0-A2 and one N adapter (about 5.6 h). Following sessions: the other 8 N adapters (about
11.2 h) and the 2,608 evaluation episodes (about 13.3 h). About 32 h over four sessions.

**Result (Kaggle, 2026-11-04/08; `week6/noise_reachability_step10_kaggle/`).** Both tests pass. Test 1, trained states
(192 paired episodes): N0 77, N1 71, N2 83 against base 1 (p 1.3e-23, 1.5e-20, 4.4e-24; 3 of 3 seeds). Test 2, task 0's
systematic states pooled (240): N 99 against A 6 (p 2.6e-25). Reported: task 0's held-out pair 14-17 of 32 against base
1, but no transfer to the held-out states of tasks 6 (0 of 64 for every seed) and 7 (6, 0, 0 of 64); one easy-state
harm, 0/4 base 3 of 16 against 0 for every N seed. Four sessions (`session*_checks.txt`); the base matches
step 4's base on all 160 shared episodes.

## Step 11: does fixed noise beat sampling on step 9's eight held-out states? (design 2026-11-04)

Step 8's test 2 passed, but 7/33 gave 25 of its 38 hits. Step 9 then ran 50 fresh `repeat` noise ids (6000-6049) on
eight other resistant states and solved 23 of 400 episodes, 10 of 300 without task 7. It ran no `sampled` episodes:
these states were selected at 0 of 32 `sampled` by step 8's screen, and a count that selected them cannot serve as their
comparison (step 8 ran fresh `sampled` episodes for this reason). Step 11 adds them. No training.

**Hypothesis.** Written before any step-11 episode, and after step 9's `repeat` counts are known, so the claim is about
the `sampled` rate: on these eight states `sampled` noise succeeds well below step 9's `repeat` rate of 5.75%, near the
0.17% of step 8's test-2 states (1 of 600), and also without task 7.

**Protocol (fixed before the run).** As steps 8 and 9 through `deep_noise_search.py`: `lerobot/smolvla_libero` at
`a24f1f3804`, `n_action_steps=10`, 520 steps, hard resets, family `sampled`, Kaggle 2 x T4 as step 9.

- *Harness, first, stops the run.* As step 9: base on init states 0-9 x seeds 0-2 per task against 7, 14, 20, 18 of 30,
  gap at most 6 (120 episodes).
- *States.* Step 9's eight: 0/14, 0/27, 4/18, 4/26, 6/14, 6/20, 7/38, 7/47, each scene-checked first (`check_scene.py`);
  a state that fails is dropped from both arms.
- *Episodes.* Noise ids 6000-6049 once per state with `sampled` noise: 400 episodes. The episode seed is 1000 + id, as in
  step 9, so each id gives a pair of episodes on one scene, `repeat` (step 9, committed in
  `week6/noise_reachability_step9_kaggle/run/`, commit `f2a067e`) and `sampled` (this run).

At most 520 episodes.

**Rule.** Two one-sided Fisher tests, `repeat` above `sampled`, as step 8's test 2, Holm at 0.05: test A pools the eight
states; test B pools the six states of tasks 0, 4 and 6. The paired one-sided McNemar on the same pairs is reported as a
cross-check, not read. If no state of tasks 0, 4 and 6 passes the scene check, test B has no
episodes and test A alone is read at 0.05. The analysis refuses step-9 files whose sha256 differs from the committed
ones, and reports (does not refuse) whether this run's package versions equal step 9's.

**Reading, fixed now.**

- *The harness failed, or no state passed the scene check:* not read.
- *A and B pass:* replicated: fixed noise beats sampling on eight new resistant states chosen in advance, and without
  task 7. The paper's claim then rests on 12 resistant states in two pre-registered tests.
- *A passes, B does not:* replicated pooled, but the effect rests on task 7 again; the paper says so.
- *Only B passes:* replicated without task 7 only.
- *Neither:* not replicated; step 8's test 2 does not extend to these states, and the paper's claim narrows to step 8's
  states.

**Power (`calibration/step11_power.py`, exact, output in `week6/noise_reachability_step11_kaggle/step11_power.txt`).**
With `repeat` fixed at step 9's counts and `sampled` at one rate on every state: at 0.5%, A passes 1.000 and B 0.935; at
1%, 0.997 and 0.647; at 2%, 0.818 and 0.148; at 3%, 0.344 and 0.020. So B finds the effect only if sampling stays under
about 1%, as on step 8's test-2 states.

**What it cannot show.** The two arms ran in different sessions on the same hardware type and commit family (step 9 at
`f2a067e`, step 11 at its own commit; between them `deep_noise_search.py` only gained `--record_dir`, which this run does not use). It does
not test whether a noise can be found without trying it on the state.

**Compute (estimate).** At step 9's rate (662 episodes in 3.9 h), 520 episodes take about 3.1 h, one Kaggle session.

**Result (Kaggle, 2026-11-08; `week6/noise_reachability_step11_kaggle/`).** Replicated: both tests pass. Test A, eight
states: `repeat` 23/400 against `sampled` 3/400 (one-sided Fisher p 3.4e-5); test B, tasks 0, 4, 6: 10/300 against
2/300 (p 0.018), both under Holm at 0.05; paired McNemar 4.4e-5 and 0.019. Task 6's two states had no success in
either arm. Harness within 6 on all four tasks, all eight states passed the scene check, step 9's files matched their
sha256 and the package versions equal step 9's.

## Step 12: does a second round of constant-noise search and training improve on the first? (design 2026-11-08)

Step 10 was one round of expert iteration with constant noise as the exploration: search, keep the successes, train.
It made most trained states solvable with sampled noise, but left some weak (task 6's trained states 3-9 of 32, 0/5 at 1-4
of 16) and did not reach the held-out states of tasks 6 and 7. Step 12 runs the loop once more, exploring with round 1's
adapter instead of the base, and asks whether the second round improves on the first where the first fell short. It is
experiment A of the RL follow-ups (the others: online RL on the weights; a learned per-scene noise).

**Hypothesis.** Written before any step-12 episode, after step 10's results: on the states round 1 left weak, the
round-2 adapter (R) trained on round 1's data plus the round-1 explorer's constant-noise successes succeeds with sampled
noise at least 10 points more often than round 1's adapter (N) with the same training seed, from about 14% (N0-N2 on
these states in step 10), on fresh episodes.

**Protocol (fixed before the run).** `lerobot/smolvla_libero` at `a24f1f3804`, `n_action_steps=10`, 520 steps, hard
resets, Kaggle 2 x T4; tasks 0, 6, 7. Inputs: step 10's last Kaggle version (adapters N<t>_<s> and its recordings).

- *States, by a rule applied to step 10's report* (`analyze_step12.py --selection` reproduces them; nothing is chosen
  on easy states). A resistant state of step 10 (trained or held out) is *weak* if N0-N2 pooled succeeded in at most 30%
  of its step-10 episodes. Per task, the highest-numbered weak held-out state is kept *held out*; the other weak states
  are *searched*. Searched: 0/2, 0/5, 0/6, 0/11, 6/8, 6/12, 6/14, 7/38 (step-10 N rates 0.29, 0.15, 0.27, 0.25, 0.17,
  0.20, 0.00, 0.01). Held out: 6/20, 7/47. *Check* states, round 1's best trained states: 0/8, 7/33.
- *Harness, first, stops the run.* Round 1's explorer N<t>_0 on four of its own step-10 evaluation episodes per task
  (0/8, 6/8, 7/33 x seeds 16-19; 12 episodes): at least 11 of 12 must reproduce step 10 exactly (success and steps).
  This checks the adapters, the input and the stack in one go; the base reproduced step 4 on 160 of 160.
- *Search (round 2's exploration).* N<t>_0 (training seed 0 only) with `repeat` noise ids 7000-7049, unused so far, once
  per searched state, successes recorded (`deep_noise_search.py --lora_dir --record_dir --record_successes_only 1`):
  400 episodes.
- *Training.* `self_filtered_bc.py --stage train` with step 10's settings (LoRA r16/alpha32 on the action expert's seven
  projections, 2,000 steps, batch 16, lr 1e-4, `--selection success`, no validation states), **from the base**, on the
  union of step 10's recordings of the task and round 2's: R<t>_<s> for tasks 0, 6, 7 x training seeds 0-2 (9 adapters).
  Retraining from the base on the union keeps R's update the same size as N's, so the comparison is about the data.
- *Evaluation, sampled noise, fresh episodes* (`self_filtered_bc.py --stage eval --lora_dir`). Seeds 48-63 on task 0 and
  48-79 on tasks 6 and 7, none used by step 10 (whose seeds also chose the states, so re-using them would favour R by
  regression to the mean). States: searched, held out and check (task 0: 2, 5, 6, 8, 11; task 6: 8, 12, 14, 20; task 7:
  33, 38, 47). Policies N0-N2 (step 10's adapters, re-evaluated) and R0-R2: 6 x 304 = 1,824 episodes.

At most 12 + 400 + 1,824 = 2,236 episodes and 9 adapters.

**Rule.** *Test 1:* per training seed i, R_i against N_i on the searched states (4 x 16 + 3 x 32 + 32 = 192 paired
episodes), exact one-sided McNemar; passes if p < 0.05 for at least 2 of the 3 seeds. *Reported, not part of the rule:*
R against N pooled over seeds on the held-out states (transfer) and on the check states (two-sided: does round 2 lose
round 1's gains?), per-state rates with exact intervals, the explorer's search hits per state, and R's training episodes
per state and round. *Reading:* the harness failed: not read. Test 1 passes: a second round of constant-noise search and
training improves on the first on the states the first left weak. A pass needs only about 6 points (power 0.28 at
+5), so it shows improvement, not the hypothesised 10; the rates are reported beside it. Otherwise: not shown at this
budget. The analysis also refuses a round-2 run whose training set is not exactly round 1's training episodes of that
seed (step 10's committed `runs/N<t>_<s>/provenance.jsonl`) plus a recording of every search success of its task.

**Power (`calibration/step12_power.py`, Monte Carlo with independent episodes, output in
`week6/noise_reachability_step12_kaggle/step12_power.txt`).** N at its step-10 rate per state (14.2% over the 192
episodes), R that rate plus d on every state: d = 0 gives a false pass 0.005 of the time; d = 0.03 passes 0.078, 0.05
0.278, 0.10 0.893, 0.15 0.999. The three seeds share their evaluation episodes, so their tests are correlated: the
false-pass rate of the 2-of-3 rule is at most 0.075 rather than the 0.005 of independent seeds (step 10's rule had the
same property). N's rate on fresh seeds is likely above 14.2%, since the states were chosen for a low step-10 rate; that
costs some power.

**What it cannot show.** Like step 10, searched states are evaluated on their own scenes, so test 1 is about those
configurations; the held-out pair is the transfer check, one state per task. One explorer seed, one further round, one
LoRA setting. If a searched state yields no search success, R has no new data there but the state stays in test 1.

**Compute (estimate).** At step 10's rates (about 170 evaluation episodes per hour on 2 x T4, 2.7-3.2 h per adapter, two
at a time): search about 2.4 h, training about 15 h, evaluation about 10.7 h; about 28 h over three sessions of 11 h.

**Result (Kaggle, 2026-11-08/14; `week6/noise_reachability_step12_kaggle/`).** Test 1 passes in all three seeds: R
against N on the searched states 46/29, 57/27 and 46/32 of 192 (one-sided McNemar p 0.0038, 7.6e-6, 0.017); pooled
149 against 88 of 576 (+10.6 points). The gain is on the states that got new data (task 0 60 to 106 of 192 and task 6 27 to
42 of 288, seeds pooled); 6/14 and 7/38, with no search success, did not move. Held out 1 against 1 of 192 (no transfer). Check
states 112 against 121 of 144, all on 0/8: R below N in every seed (10, 12, 10 against 12, 13, 16 of 16), mostly
seed 2; the report's seeds-pooled p is not quoted, since the seeds share their evaluation episodes. R7 equals N7 in all 288 episodes, so
evaluation was deterministic.

## Step 13: do the distilled adapters change success on initial states they never trained on? (design 2026-11-15)

Steps 10 and 12 evaluated their adapters on the trained states, a few check states and two held-out states per task;
neither showed transfer to held-out states of tasks 6 and 7, and step 10 saw one consistent harm (0/4, base 3 of 16, every
N 0 of 16). Whether distillation helps or hurts SmolVLA on the rest of a task's initial states, the question for the
procedure as a whole, was not measured. Step 13 measures it on Colab T4 (interchangeable with Kaggle T4: "Colab T4
check"). No training.

**Hypothesis.** Written before any step-13 episode. Neither round's adapters change task success on initial states they
never trained on by 10 points or more (steps 10 and 12 found no transfer to held-out states); a harm is as plausible
as a gain (0/4).

**Protocol (fixed before the run).** `lerobot/smolvla_libero` at `a24f1f3804`, `n_action_steps=10`, 520 steps, hard
resets, sampled noise, Colab T4 with step 8's install (one process at a time on a standard runtime).

- *States.* Tasks 0, 6, 7, initial states 30-49, minus every state in any N or R training set (from their committed
  provenance: only 7/33), so 59 states, chosen by this rule and not by outcome. 7/38 and 7/47 (resistant, searched or
  held out in step 12) are part of the population.
- *Policies.* The frozen base, step 10's N<t>_0-N<t>_2 and step 12's R<t>_0-R<t>_2, read from the archive on Google Drive
  and checked against the archive manifests' sha256. R7_s's weights are byte-identical to N7_s's (step 12 retrained
  them on the same data with the same seed), so R7_s is not run: its episodes are N7_s's, and the notebook and the
  analysis check the identity before using it.
- *Episodes.* Seeds 200-207 (8; no (task, state, seed) episode of these ran before) x the 59 states for each policy: 472 per policy, 3,304 minus R7's 456
  = 2,848 run.
- *Harness, every session, stops the session.* N<t>_0 on the Colab T4 check's 12 episodes (step 10's, Kaggle T4): at
  least 11 of 12 must reproduce exactly, and the session's package versions must equal the accepted sessions', so a
  session on another driver or PyTorch build is caught before it adds episodes.

**Rule.** Per training seed s and adapter family X in {N, R}: X_s against the base on the 472 paired episodes, exact
two-sided McNemar. X *changes* task success if p < 0.05 in at least 2 of 3 seeds with the same sign; the sign is the
reading (helps or hurts). N and R are read separately. *Reported, not part of the rule:* per task and per seed counts with
exact intervals, R against N per seed (two-sided), per-state counts, and counts pooled over seeds without a pooled p (the
seeds share their episodes). *Reading:* a harness failed: that session is not read (its episodes are refused). N or R
changes: distillation helps (or hurts) SmolVLA on unseen initial states of the trained tasks. Neither changes: no change
of 10 points or more shown; smaller changes are not ruled out.

**Power (`calibration/step13_power.py`, Monte Carlo, base at 0.40, independent episodes; the cautious side; output in
`week6/noise_reachability_step13_colab/step13_power.txt`).** 8 seeds per state: no change is found 0.002 of the time
with independent seeds (more, at most about 0.05, since the seeds share their episodes); a change of 10 points in
either direction is found 0.95 of the time, 5 points 0.24, 3 points 0.05. 12 seeds would give 0.43 at 5 points for 1.5
times the episodes.

**What it cannot show.** Three tasks and one checkpoint; states 30-49 only; an adapter's effect on other tasks (each
adapter is evaluated only on its own task).

**Compute (estimate).** About 70 episodes per hour on one Colab T4 process (measured in the Colab T4 check) less model
loading: about 45 h of runtime, about 50 compute units at 1.15 per hour, over several sessions.

**Checks before the run (2026-11-15).** Two base episodes of task 7 (states 30 and 49, seed 200) ran locally through the
notebook's evaluation command and wrote the folder layout the analysis reads. Each session's harness runs in
`harness_pending/` and is moved to `harness/` only when it passes (to `harness_failed/` otherwise), so a session cut
short or on another stack leaves nothing the analysis reads.

**Result (Colab T4, 2026-11-16/19, eight sessions; `week6/noise_reachability_step13_colab/`).** Neither N nor R is shown
to change task success on the unseen states by 10 points or more; smaller changes are not ruled out (power 0.24 at 5
points). Consistent with the hypothesis. Per seed, against the base's 253 of 472: N 260, 286, 253 (two-sided McNemar p
0.65, 0.017, 1), R 268, 292, 260 (p 0.29, 0.0058, 0.65); only seed 1 is below 0.05. Reported, not part of the rule: R
against N p 0.47, 0.56, 0.5; per task (post hoc, not tested), every adapter is above the base on task 0 (87-99 of 160
against 58) and 7 of the 9 distinct adapters are below it on tasks 6 and 7 (task 7: N0, N1, N2 90, 102, 89 against 106
of 152). Harness 12 of 12 in every session.

## Step 14: is round 2's loss on 0/8 real, and is it dilution? (design 2026-11-15)

In step 12, round 2's adapters R0_s scored below round 1's N0_s on round 1's best trained state 0/8 in every training
seed (R 10, 12, 10 against N 12, 13, 16 of 16), most of it in seed 2. The base never solves 0/8 (0 of 16 in step 10), so
the gain there comes only from training on its constant-noise successes. R0_s trained on round 1's 37 task-0 episodes
plus 13 search successes, for the same 2,000 steps as N0_s. Training samples frames uniformly, and R0_s's set has 7,309
frames against N0_s's 5,473 (the archived recordings), so each frame, 0/8's 2,582 among them, was sampled about 25% less
often. Step 14 asks whether the loss is real and whether this dilution causes it. Task 0 only; no search.

**Hypothesis.** Written before any step-14 episode. (A) On 0/8 with fresh seeds, N0_s succeeds more often than R0_s
(step 12: 85% against 67%, seeds pooled). (B) An adapter L0_s trained on exactly R0_s's training set but for 2,671
steps, so that each frame is sampled as often as in round 1 (2,000 x 7,309 / 5,473 steps), succeeds more often on 0/8 than
R0_s, close to N0_s. Step 12's 0/8 gap rests mostly on one seed, so the true gap may well be smaller than 0.19.

**Protocol (fixed before the run).** `lerobot/smolvla_libero` at `a24f1f3804`, `n_action_steps=10`, 520 steps, hard
resets, Kaggle 2 x T4. Inputs: step 10's last Kaggle version (adapters N0_s, round 1's recordings) and step 12's last
version (adapters R0_s, the search's recordings).

- *Harness, first, stops the run.* N0_0 on step 12's harness episodes (0/8, seeds 16-19) and R0_0 on four of step 12's
  own evaluation episodes (0/8, seeds 48-51): at least 7 of these 8 must equal the committed rows (success and steps).
- *Training.* L0_s for training seeds 0-2: `self_filtered_bc.py --stage train` with step 10's and step 12's settings
  (LoRA r16/alpha32 on the action expert's seven projections, batch 16, lr 1e-4, warmup 100, `--selection success`, no
  validation states), from the base, on the same recordings as R0_s (step 10's task-0 recordings and step 12's task-0
  search successes), except `--train_steps 2671`. The cosine schedule decays over the run, so it is stretched with it.
  The analysis refuses an L0_s whose training episodes are not exactly R0_s's (step 12's committed provenance).
- *Evaluation, sampled noise, fresh seeds* (none used before; step 10 used 16-47, step 12 48-79). *Check:* 0/8 x seeds
  80-175 (96) for N0-N2, R0-R2 and L0-L2: 864 episodes. *Searched:* 0/2, 0/5, 0/6, 0/11 x seeds 80-95 (16) for R0-R2 and
  L0-L2: 384 episodes.

At most 8 + 864 + 384 = 1,256 episodes and 3 adapters.

**Rule.** *Test A:* per training seed s, N_s against R_s on 0/8 (96 paired episodes), exact one-sided McNemar (N
better); passes if p < 0.05 in at least 2 of 3 seeds. *Test B:* per seed, L_s against R_s on 0/8, one-sided (L better),
the same 2-of-3 rule. The two answer different questions and are read separately. *Reported, not part of the rule:* L
against N on 0/8 per seed (two-sided), L against R on the searched states per seed (two-sided: does longer training
keep round 2's gain?), per-state counts with exact intervals, and counts pooled over seeds without a pooled p (the
seeds share their evaluation episodes, so pooled pairs are not independent). *Reading:* the harness failed: not read.
A and B pass: round 2's loss on 0/8 is real and training long enough to keep round 1's passes per episode reduces it,
so dilution is a cause. A passes, B does not: the loss is real; longer training was not shown to remove it. A does not
pass: the loss is not replicated at this budget, and B, if it passes, shows only that longer training raises 0/8 above
R.

**Power (`calibration/step14_power.py`, Monte Carlo, independent episodes; the cautious side; output in
`week6/noise_reachability_step14_kaggle/step14_power.txt`).** Higher policy at step 12's N rate on 0/8 (0.854), 96
episodes per seed, 2-of-3 rule: equal rates pass 0.003 of the time; a gap of 0.05 passes 0.086, 0.10 0.474, 0.19
(step 12's) 0.974. At 64 episodes per seed the last two would be 0.271 and 0.845. The three seeds share their
evaluation episodes, so their tests are correlated and the false-pass rate of the 2-of-3 rule is above the 0.003 of
independent seeds (at most the per-seed rate, about 0.05; step 12 has the same property).

**What it cannot show.** One task, one state for the loss; one way of compensating for dilution (more steps; balanced
sampling between rounds is another). A pass of B does not separate "more passes per round-1 episode" from "more training
overall".

**Compute (estimate).** N and R are evaluated first (768 episodes, about 4.5 h at about 170 per hour), then L0_0 and
L0_1 train together and L0_2 alone (about 3.8 h each at step 12's 5.2 s per step; one T4 waits during the third), then L
is evaluated (480 episodes, about 2.8 h): about 15 h, two sessions.

**Checks before the run (2026-11-15).** The union of step 10's and step 12's archived task-0 recordings, put through
`self_filtered_bc.split_episodes` with `--selection success`, gives exactly R0_s's committed 50 training episodes, in
the same order, for all three seeds. `check_step14_data.py`, which the
notebook runs on the linked folder before training, reports the same. One 0/8 episode of R0_0 (archived adapter) ran locally through the notebook's
evaluation command and wrote the folder layout and provenance the analysis reads.

**Result (Kaggle, 2026-11-15/16; `week6/noise_reachability_step14_kaggle/`).** Neither test passes: round 2's loss on
0/8 is not replicated at this budget, and longer training was not shown to help. Test A, N against R on 0/8: 83/73,
86/82, 89/84 of 96 (one-sided p 0.021, 0.25, 0.15). Test B, L against R: 84/73, 69/82, 78/84 (p 0.026, 0.997, 0.92).
Reported: L below N in seeds 1 and 2 (two-sided p 0.0023, 0.0074); L above R on the searched states (42/33, 41/35,
41/29 of 64), mostly on 0/5. Harness 8 of 8.

## Step 15: are 6/14 and 6/20 unreachable, and did distillation lose 7/38's constant-noise solutions? (design 2026-11-16)

Two of task 6's resistant states have never been solved by anything, and one state of task 7 lost its solutions after
training (committed runs, all on Kaggle T4). **6/14 and 6/20** are the only states in the committed runs on which a
constant noise has never succeeded: 0 of 70 `repeat` episodes of the base on each (step 9: 50 fresh ids and 20 library
noises), on 6/14 also 0 of 50 of round 1's adapter N6_0 (step 12's search), and on each 0 of 114 sampled-noise episodes
of the base (steps 8, 10, 11) and 0 of 288 of N0-N2 and R0-R2 (steps 10, 12). Every other state searched with constant
noise (23 states, tasks 0, 4, 6, 7, 8) was solved at least twice. They bear on the paper's reading that sampling's
failures are rare rather than unreachable. **7/38** is solvable: the base solved it with 7 of 50 fresh `repeat` ids
(step 9), but N7_0, trained on 7/33 only, solved 0 of 50 (step 12's search, other ids). If distillation removed
constant-noise solutions the base had, exploring with the current adapter, as step 12 did, loses them, which matters
for further rounds. No training.

**Hypotheses.** Written before any step-15 episode. (A) 6/14 and 6/20 are rare, not unreachable: the base with fresh
`repeat` noises solves each at a rate of at least 0.5%, so 400 noises find at least one success on each. (B) On 7/38,
round 1's adapters N7_0-N7_2 succeed with constant noise less often than the base on the same noises (step 9's base
7 of 50 against step 12's N7_0 0 of 50).

**Protocol (fixed before the run).** `lerobot/smolvla_libero` at `a24f1f3804`, `n_action_steps=10`, 520 steps, hard
resets, Kaggle 2 x T4, `deep_noise_search.py --family repeat` (step 12's command; `--lora_dir` for the adapters).
Inputs: step 10's last Kaggle version (adapters N7_0-N7_2, checked against their archived sha256). Fresh noise ids
9000-9399, unused so far (the `repeat` ids in committed runs are 0-69, 100-399, 1000-1599, 6000-6049, 7000-7049).

- *Scene check, first* (`check_scene.py`, as steps 9 and 11): 6/14, 6/20 and 7/38; a state that fails is dropped, not
  replaced.
- *Harness, first, stops the run.* The base on 10 of step 9's 7/38 episodes (ids 6017, 6019, 6021, 6023, 6025, 6030,
  6040, its seven successes, and 6000-6002) and N7_0 on step 12's harness episodes of 7/33 (seeds 16-19, sampled noise):
  at least 13 of these 14 must equal the committed rows (success and steps). Step 9 ran at another commit (`f2a067e`),
  and its constant-noise episodes have not been replayed exactly in a later session, so this also tests that. The
  harness stops test A as well (one harness for the run's stack), even if 7/38 fails its scene check.
- *Test A episodes:* the base on 6/14 and on 6/20 with ids 9000-9399 (400 each, 800). Every success is replayed once
  with the same id; a success counts only if the replay also succeeds.
- *Test B episodes:* the base, N7_0, N7_1 and N7_2 on 7/38 with ids 9000-9199 (200 each, 800).

At most 14 + 800 + 800 = 1,614 episodes plus the replays of A's successes.

**Rule.** *Test A, per state:* passes if at least one success replays. Otherwise the reading is an exact one-sided 95%
upper bound of 0.75% on the base's per-noise rate there (0 of 400). *Test B:* per training seed s, the base against
N7_s on the 200 paired noise ids, exact one-sided McNemar (base better); passes if p < 0.05 in at least 2 of 3 seeds.
The three readings (6/14, 6/20, B) are made separately. *Reported, not part of the rule:* success counts with exact
intervals per policy and state, N7_s against the base two-sided, and the steps of the successes. *Reading:* the harness
failed: not read. A passes on a state: it is rare, not unreachable. A passes on both: every resistant state searched so
far has been solved by a constant noise. A does not pass on a state: it stays unsolved below 0.75% per noise, a limit
the paper states. B passes: distillation on 7/33 removed constant-noise solutions of 7/38 that the base had, so later
rounds should also search with the base. B does not pass: step 12's 0 of 50 is not shown to be more than chance at
this budget.

**Power (`calibration/step15_power.py`; exact for A, Monte Carlo for B with the base's outcome per id shared by the three
seeds, the cautious side; output in `week6/noise_reachability_step15_kaggle/step15_power.txt`).** A, 400 noises per
state: a true rate of 0.2% is found 0.55 of the time, 0.5% 0.87, 1% 0.98 (600 noises: 0.70, 0.95, 0.998). B, base at
step 9's 0.14, 200 paired ids per seed: equal rates pass 0.017 of the time; N7 at 0.10 passes 0.24, 0.07 0.72, 0.035
0.99, 0 1.00 (100 ids: 0.13, 0.40, 0.84, 1.00).

**What it cannot show.** A uses the base only, and a pass shows that a solution exists, not that it is easy to find. B
compares one adapter family on one untrained state of task 7; it does not show whether the same holds on other tasks,
nor why.

**Compute (estimate).** Almost every episode fails and runs all 520 steps, so step 9's overall rate (662 episodes in
3.9 h, many short successes) is too high. With four jobs at once, a 10-episode process took 14.3 min for the base on
task 6 (step 9) and 15.8 min for N7_0 on 7/38 (step 12; median gaps between provenance records): about 4.8 h per
200-episode job of the base and 5.3 h per adapter job, about 10 h for the eight jobs in two waves, plus about 0.8 h for
the install, checks and harness. So two sessions: one of 11 h and one of about 1.5 h, within the 14 h left this week.

**Result (Kaggle, 2026-11-17, one session; `week6/noise_reachability_step15_kaggle/`).** Tests A and B pass. A: the
base solves 6/14 with 1 of 400 fresh `repeat` noises and 6/20 with 3 of 400, every success replays, so both are rare,
not unreachable. B: on 7/38 the base succeeds with 19 of 200 paired noises against 5, 7 and 2 for N7_0-N7_2 (one-sided
McNemar p 0.0022, 0.0038, 3.8e-5), so distillation on 7/33 removed solutions the base had. Harness 14 of 14.

## Colab T4 check: does a Colab T4 reproduce Kaggle T4 episodes? (design 2026-11-15)

Not an experiment of the paper but a check of the platform, before Colab T4 time (Colab Pro, about 1.15 compute units
per hour) is used for experiments that pair with, or continue, the Kaggle T4 runs. A fixed noise reproduces an episode
on the same GPU type but not across types (all 73 Kaggle T4 successes replayed on Kaggle T4; 30 of 49 A100 successes
replayed on T4). The same GPU model on another platform can still differ through the driver, the CUDA build of PyTorch
or the image's libraries, so the question is tested, not assumed.

**Protocol (fixed before the run).** `lerobot/smolvla_libero` at `a24f1f3804`, `n_action_steps=10`, 520 steps, the
install of the Kaggle notebooks (step 8's cells), Colab T4 runtime. Episodes: step 12's harness episodes, task 0 state 8,
task 6 state 8, task 7 state 33, seeds 16-19 (12 episodes), each run twice: by the frozen base and by step 10's adapter
N<t>_0 (24 episodes). Step 10 ran all 24 on Kaggle T4 (`week6/noise_reachability_step10_kaggle/run/task_<t>/eval/
<base|N0>/`), and step 12's harness reproduced the 12 N0 episodes on Kaggle T4 in 12 of 12. The adapters are step 10's
archived files, read from the archive's copy on Google Drive and checked against their sha256. `noise_reachability/colab_t4_check.ipynb` (built by
`build_colab_t4_check_notebook.py`); `analyze_colab_t4_check.py` compares.

**Rule.** An episode reproduces if its success and its number of steps equal step 10's. Colab T4 is interchangeable
with Kaggle T4 for paired comparisons and for continuing the Kaggle runs if at least 11 of 12 reproduce for each policy
(the threshold step 12 used for its own sessions). Otherwise Colab T4 is used only for self-contained experiments, in
which every compared arm runs on Colab T4. The analysis reports the episodes that differ and whether the package
versions equal step 10's, and refuses a run on another GPU, at other settings, or with missing or extra episodes.

**What it cannot show.** 24 episodes on three tasks: a pass makes large differences unlikely, not impossible; a Colab
session on another driver could still differ, so a Colab experiment that pairs with Kaggle episodes repeats this check
as its own harness.

**Compute (estimate).** About 1 h with the install, about 1-2 compute units. A local smoke run (RTX 4090) of one base and
one N0_0 episode through the notebook's command: both ran and wrote the expected files; N0_0's episode took 265 steps
against 268 on Kaggle T4, an example of the GPU-type sensitivity this checks.

## Step 16: is which constant noise suits a state shared across a task, and predictable from the scene? (design 2026-11-20)

The first experiment of the full paper (stage 2). The paper's method helps only the states it searched (steps 10, 12
and 13), and step 9 found no evidence that a noise which solves one state helps another, at power of only 0.25-0.55.
A method that chooses one constant noise per episode for a state it has never searched (a learned critic or prior over
the noise, or a per-task "golden ticket", arXiv 2603.15757) needs one of two things: noises whose quality is shared by
a task's states, or a link between the scene and which noise suits it. The committed runs cannot measure either: their
4,364 `repeat` episodes cover 25 states, mostly with different noise ids on each. Step 16 runs the same fresh noise ids
on every state 0-29 of the four weak tasks with a fixed scene (a crossed map). No training. It is also the training
data of such a method and gives the per-task ticket baseline.

**Split, fixed now for the full paper.** *Search split:* states 0-29 of tasks 0, 4, 6 and 7 (every earlier
constant-noise search is among them). *Held out:* states 30-49 of the same tasks, without 7/33, 7/38 and 7/47, which
were searched (steps 8, 9, 15); they are kept for testing a method later and are used for no design or tuning decision
before then. Task 8 stays out (its initial state does not fix the stove).

**Hypotheses.** Written before any step-16 episode. (T1) A constant noise's quality is shared across a task's states:
for a state, the ids that succeed more often on the task's other states also succeed more often on it. (T2) Which
noise suits a state depends on the scene: the ids that succeed on the states nearest to it in scene (initial object
poses) rank its successes better than the ids that succeed on the task's states as a whole.

**Protocol (fixed before the run).** `lerobot/smolvla_libero` at `a24f1f3804`, `n_action_steps=10`, 520 steps, hard
resets, Kaggle 2 x T4, `deep_noise_search.py --family repeat` of the base (step 9's command). Fresh noise ids
10000-10049 (the `repeat` ids in committed runs are 0-69, 100-399, 1000-1599, 6000-6049, 7000-7049, 9000-9399), episode
seed 1000 + id, in five parts of 10 ids (one process per state and part).

- *Scene check, first* (`check_scene.py`, four at a time): every one of the 120 states; a state that fails is dropped,
  not replaced.
- *Harness, first, stops the run.* The base on 12 of step 15's committed 7/38 episodes (Kaggle T4, commit 16a03fb):
  ids 9007, 9008, 9012, 9019, 9022 and 9045 (successes) and 9000-9005 (failures). At least 11 of the 12 must equal the
  committed rows (success and steps).
- *Map:* part j runs ids 10000 + 10j to 10009 + 10j once on every state that passed its scene check: 1,200 episodes per
  part, 6,000 in all.
- *Part 1's gate.* Parts 2-5 run only if, after part 1, at least 10% of the 120 states (12) have both a success and a
  failure (a dropped state counts as not having both). Otherwise the map cannot tell noises apart within a state and
  the step stops for a redesign, reported as such.

At most 120 scene checks + 12 + 6,000 episodes.

**Rule (`step16_g1.py`, run locally on the finished map; parts 1-5).** A state is *informative* if it has at least one
success and one failure among its 50 episodes. For state s and id k of task t, *flat(s, k)* is the success rate of k on
t's other map states and *near(s, k)* its rate on the 8 map states of t nearest to s, by Euclidean distance in the
varying object coordinates of the LIBERO init-state vectors (the objects' x-y positions, 8-16 per task; the arm's
joints, columns 1-7, are left out), each z-scored over the task's 50 init states (`step16_contexts.json`, written by
`step16_g1.py --write_contexts` from LIBERO's installed files, sha256 recorded; information the policy does not get).
AUROC_s(score) is the Mann-Whitney AUROC of the score for s's successes against its failures, ties counting one half.
Both statistics rank ids within a state, so a state's difficulty does not enter the statistics; it can enter T2's null,
which is why that null is stratified.

- *T1* = mean over informative states (tasks pooled) of AUROC_s(flat) - 0.5. Null: each state's outcomes are permuted
  over its ids independently.
- *T2* = mean over informative states of AUROC_s(near) - AUROC_s(flat). Null: within each task the contexts are permuted
  only among states of similar difficulty: the task's states sorted by success count (ties by index) in consecutive
  strata of 5 (a remainder joins the last stratum). This keeps every outcome and the link between scene and difficulty,
  and breaks only the link between scene and which ids succeed. A free permutation would be invalid: if the scene sets
  a state's difficulty, its near neighbours share that difficulty and so carry the shared id effect better than random
  ones, and T2 would pass without any scene-dependent choice of noise (found in the pre-launch review; see the power
  table). Given the success counts, a model logit = a_s + b_k leaves the outcomes independent of the scene, so the
  stratified permutation is exact within equal counts and approximate within strata.

Each test is one-sided, p = (1 + #{permuted >= observed}) / (1 + 5,000), permutation seeds 16 and 17, and the two are
Holm-corrected at 0.05. `step16_g1.py` refuses any table but the complete map (tasks 0, 4, 6 and 7, ids 10000-10049,
states within 0-29), so the step is read on all five parts only; the notebook names each session's table by its number
of parts (`step16_table_parts<n>.csv`). *Reported, not part of the rule:* per-task success counts, the informative states per task,
the per-task statistics, and the best global ticket per task (the id with the highest rate over its task's states).

**Reading.** *The harness failed:* not read. *Part 1's gate fails:* stop; too few states with both outcomes to learn
from. *T2 passes:* which noise suits a state is predictable from the scene; the next step replaces the privileged
init-state vector by the policy's own features of the first observation and tests a learned choice on the held-out
states. *T1 passes, T2 does not:* a noise's quality is shared within a task, but no link to the scene is shown; a
per-task ticket is the ceiling for choosing one noise without search. *Neither:* good noise is not shown to be shared
or predictable from the scene, a well-powered statement in place of step 9's null.

**Power (`calibration/step16_power.py`; Monte Carlo with the tests' own code, 100 simulations of 100 permutations at
level 0.025, the stricter Holm level; outputs in `week6/noise_reachability_step16_kaggle/step16_power.txt` and
`step16_level.txt`; estimates).** Outcomes are simulated with logit = a_s + b_k + c_sk: state difficulty a_s, sd 2, a
shared id effect b_k ~ N(0, sd^2) per task (T1), and a scene-dependent effect c_sk = sd x <z_s, v_k> / sqrt(2), smooth
in a 2-d scene latent z_s (T2), seen through a context of z_s plus 0 or 13 irrelevant coordinates. At 50 ids per state,
T1: id sd 0, 0.3, 0.5, 1.0 -> 0.04, 0.70, 1.00, 1.00 (10 ids: 0.02, 0.26, 0.78, 1.00). T2 with 8 neighbours and strata
of 5: interaction sd 0, 0.5, 1.0, 1.5 -> 0.02, 0.73, 1.00, 1.00 without irrelevant coordinates and 0.00, 0.23, 0.91, 1.00
with 13 (5 neighbours: 0.02, 0.18, 0.91, 1.00 with 13; 20 ids: 0.01, 0.09, 0.69, 1.00). *The confound:* difficulty set
by the scene (a_s = conf x z_s1 plus the rest of its variance), id sd 1.0, no scene-dependent effect, so T2 must not
pass. A free permutation of the contexts rejects in up to 0.11 of simulations (conf 2); the stratified null in 300
simulations rejects at 0.020 and 0.040 (conf 0 and 2, no irrelevant coordinates) and 0.033 and 0.007 (13 irrelevant)
at level 0.025 (0.043-0.067 at 0.05): approximately valid, somewhat liberal when the scene sets difficulty strongly.
The neighbour count (8) and stratum size (5) were chosen on these simulations, before any step-16 episode; the step is
read on all five parts only.

**What it cannot show.** The context is the simulator's initial state, not what the policy sees, so a pass of T2 shows
that a link exists, not that the policy's observations carry it. One checkpoint, four tasks, the base only; a fixed
noise is deterministic per GPU type, so the map holds for Kaggle T4. Nearest neighbours in an unweighted pose space
can miss a link carried by a few coordinates, so a failed T2 does not exclude one.

**Compute (estimate).** About 167 episodes per hour with four jobs (steps 9 and 15): about 7.2 h per part, plus about
1 h for the 120 scene checks and 0.8 h for the install, wrapper checks and harness. Part 1 in one session (about 9 h,
STOP_AT_H 11), parts 2-5 in about three more (about 29 h): about 38 h in all, within roughly one week of the Kaggle
quota. A local smoke run (RTX 4090, shared with another job) through the notebook's commands, one episode each: the scene
check of 0/0 passed, the harness episode (id 9000) equalled step 15's committed row, a map episode on 0/0 wrote its row
(64 s), and every provenance record met the analysis's rules for its folder (the full check refused it, as it should,
for the uncommitted tree and the GPU); `week6/noise_reachability_step16_kaggle/smoke_local.txt`. It checks that the code
runs, not any rate, and ran before the review's changes, which touch only the analysis (`step16_g1.py`), the contexts
and the notebook's table names, not the episode commands.

**Result (Kaggle, 2026-11-21/22, three sessions; `week6/noise_reachability_step16_kaggle/`).** T1 and T2 both pass
(Holm, 0.05). T1 0.169 over 115 informative states, p 0.0002: a constant noise's success is shared within a task. T2
0.0028, stratified null mean -0.032 (sd 0.010), p 0.0006: the scene's nearest states rank a state's ids better than
states of similar difficulty with the scene link broken, so a scene-dependent component exists. It is small in absolute
terms: near (8 states) ranks the ids about as well as flat (all other states), mean AUROC 0.614-0.726 against
0.640-0.731 by task (`step16_describe.txt`, descriptive). ENEI goes ahead as the reading says; its next test has to
beat the per-task ticket. Harness 12 of 12; 6,000 map episodes, 2,049 successes.

## Step 17: does what the policy sees choose a state's noise better than the per-task ticket? (draft 2026-11-23)

*Draft. d and lambda are fixed (2026-11-23, by `calibration/step17_power.py`); the rest is fixed once a fresh-context
review has read it. No step-17 feature has been computed.*

Gate G1 of the Stage 2 plan, finished. Step 16 showed that which constant noise suits a state has a scene-dependent
component, but only with privileged contexts (the simulator's object poses) and a nearest-neighbour score, and that
score ranked the ids no better than the per-task ticket in absolute terms. A method that picks one noise per scene
without search (ENEI) sees only the policy's own inputs, and it has to beat that ticket. Step 17 asks both questions on
step 16's map, which is its training data: no new map episodes, and no training of the policy.

**Data, fixed now.** Step 16's complete table: tasks 0, 4, 6 and 7, states 0-29, ids 10000-10049, one `repeat` episode
each on Kaggle T4 (6,000 episodes, 115 informative states). States 30-49 stay held out for H1': step 17 computes no
feature of them and uses them for nothing. The step-16 outcomes are already known (T1, T2 and the descriptive table);
no step-17 choice is made on them. The free choices (below) are fixed on simulated maps before any feature exists.

**Hypothesis (U1).** Written before any step-17 feature. A critic over the policy's features of the first observation
and the noise id ranks a left-out state's ids better than the per-task ticket: the ids it scores higher succeed more
often on that state than the ids the task's other states favour.

**Features (Kaggle 2 x T4, the step-16 stack: `lerobot/smolvla_libero` at `a24f1f3804`, `n_action_steps=10`, hard
resets).** For each of the 120 map states, one episode of id 10000 (`deep_noise_search.py --family repeat`, step 16's
command, with `--feature_dir`) with a recording wrapper (`first_features.py`) around the fixed-noise wrapper: at the
episode's first inference it stores
`noise_steering.prefix_features` (the VLM prefix output averaged over valid tokens, plus the first 8 entries of the
normalised state; the code steps 3 and 5b used), then the episode continues unchanged. The prefix pass draws no
random numbers and comes before any action, so the features do not depend on the noise id; the episode itself is the
check that the features come from the map's scene.

- *Feature check, stops the run (`analyze_step17.py --gate features`).* The 120 episodes must equal step 16's committed
  rows for id 10000 (success and steps) on at least 114 of 120 states; a state that differs is dropped. On four states
  (0/0, 4/0, 6/0, 7/0) a second episode, id 10001, must equal its committed row and store bit-identical features. These
  episodes are the run's harness; step 16's scene checks are not repeated (an episode that reproduces its committed
  row was run on the committed scene).
- Features: one JSON file per episode (968 float32 values, written exactly; the results zip leaves npz files out),
  written before the episode's row, with the episode's task, state, id, seed, success and steps. `analyze_step17.py`
  collects the kept states into `step17_features.json`; `step17_g1b.py` reads it with step 16's committed table
  (sha256-checked). Provenance: one clean commit, T4 only, as step 16's.

**Critic (`step17_g1b.py`, run locally on CPU).** Per task and left-out state s (leave one state out), fitted on the
task's other 29 states x 50 ids:

    logit P(success | r, k) = a_r + b_k + f(r) . w_k

f(r) is the first d principal components of the training states' features (the PCA and its z-scoring are fitted on
those 29 states only, then applied to s), a_r a per-state difficulty, b_k a shared id effect, w_k an id's response to
the scene. Ridge penalty lambda on w, 1e-3 on a and b; L-BFGS (`scipy.optimize`) from zero, so the fit is
deterministic. The score of id k on s is b_k + f(s) . w_k (a_s does not change a ranking within s). With w = 0 it is a
smoothed per-task ticket.

- *d = 8, lambda = 10*, chosen from d in {2, 4, 8} and lambda in {0.1, 1, 10} by `calibration/step17_power.py` before
  any feature was computed: the pair with the highest mean power over feature shares 0.05, 0.2 and 0.5 at interaction
  sd 1.0 (stage `select`), then its level without an interaction under the confound (stage `level`), which had to stay
  at or below 0.05 within its standard error (else the next pair by power). Results under "Power".

**Rule.** As step 16, AUROC_s is the Mann-Whitney AUROC of a score for s's successes against its failures over its 50
ids (midranks), and flat(s, k) is id k's success rate on the task's other states (the per-task ticket's ranking).

- *U1* = mean over informative states (tasks pooled) of AUROC_s(critic) - AUROC_s(flat). Null: step 16's stratified
  permutation of the feature rows within each task (strata of 5 states by success count), with the PCA and the critic
  refitted on every permuted copy; this keeps every outcome and the link between scene and difficulty, and breaks only
  the link between scene and which ids succeed. One-sided p = (1 + #{permuted >= observed}) / (1 + 1,000), permutation
  seed 18, level 0.05 (one test, no correction).
- *D* (decision value) = mean over all kept states (120 unless the feature check dropped some; flat is computed over
  the kept states too) of the success rate of the critic's 5 top-scored ids minus that of flat's 5 (ties broken by the
  lower id; flat's rates in steps of 1/29 tie often, the critic's scores rarely). It measures what choosing a noise by
  the critic gains over the ticket.
- **U1 passes** if p <= 0.05, U1 > 0 and D > 0. The two sign conditions are there because step 16's T2 passed its
  permutation test while near ranked the ids no better than flat: beating the null is not beating the ticket.

The sign conditions rest on point estimates, and the permutation p compares the critic with critics on shuffled
features, not with the ticket; so a pass says the critic is above the null and not below the ticket, and the reported
intervals below say by how much it is above (review of 2026-11-23).

*Reported, not part of the rule:* per-task U1 and D; a paired bootstrap 95% interval over states for U1 and for D
(2,000 resamples, seed 19; approximate, since a task's leave-one-out fits share data); and U1 and D of the critic with
its interaction switched off (lambda 1e8, w ~ 0, a smoothed per-task ticket), which separates "the features help" from
"the logistic smoothing helps" (all in `step17_g1b.py`'s report); and, in a `step17_describe.py` written after
the run and before U1 is read, the same rule with a nearest-neighbour score in feature space (m = 8, step 16's near)
and with step 16's privileged contexts in the critic, for comparison, and a probe of whether the features carry the
scene: leave-one-state-out ridge R^2 from the features to the privileged object coordinates.

**Reading.** *The feature check fails:* not read. *U1 passes:* the critic over the policy's own view of the first observation ranks a state's
noises above the shuffled-feature null and not below the ticket, by the margin the intervals show; D1 and H1' go ahead
with this critic, fixed on states 0-29, as ENEI's first version, and H1' still has to beat the ticket on held-out
states. If the switched-off critic's U1 is as large as the critic's, the gain is the smoothing, not the features. *p <= 0.05 but U1 or D is not above 0:* a scene signal reaches the features but does not beat the
ticket; ENEI reduces to the per-task ticket, and D1 is not run for it. *p > 0.05:* not shown that the policy's view
predicts which noise suits a scene; the ticket is the ceiling for choosing one noise without search. If the probe
shows that the features carry the object poses poorly, a failure is about the pooled features, not about the scene.

**Power (`calibration/step17_power.py`; Monte Carlo with the rule's own code, as step 16's; estimates, local CPU,
outputs in `week6/noise_reachability_step17/step17_power_{select,level,curve}.txt`).** Simulated maps as in step 16's
power (logit = a_s + b_k + c_sk, c_sk smooth in a 2-d scene latent, state sd 2), seen through simulated 64-d features:
the latent mixed in with 20 irrelevant directions, the latent carrying a share 0.05, 0.2 or 0.5 of the feature
variance (nothing is known about this share in the real features, so a range). A simulation passes under the rule's
own condition (p <= 0.05, U1 > 0, D > 0).

- *select* (50 simulations of 50 permutations per cell, interaction sd 1.0, id sd 0.5), pass rate at shares 0.05, 0.2,
  0.5: d 8, lambda 10: 0.34, 0.94, 0.96 (mean 0.75, the highest); the other eight pairs 0.04-0.14, 0.78-0.94,
  0.96-1.00 (means 0.62-0.68). The lead comes from share 0.05; at 0.2 and 0.5 the pairs are within noise of each other.
- *level* (d 8, lambda 10; 300 simulations of 100 permutations; no interaction, id sd 1.0): share 0.2: 0.027 (se
  0.009) and 0.030 (0.010) with the scene setting difficulty at conf 0 and 2; share 0.5: 0.023 (0.009) and 0.033
  (0.010). The stratified null holds its level under the confound here.
- *curve* (d 8, lambda 10; 100 simulations of 100 permutations, id sd 0.5), pass rate at interaction sd 0, 0.5, 1.0,
  1.5: share 0.05: 0.02, 0.12, 0.24, 0.52; share 0.2: 0.04, 0.39, 0.89, 0.97; share 0.5: 0.01, 0.51, 0.94, 1.00. Power
  0.8 needs an interaction sd of about 1.0 when a fifth or more of the feature variance follows the scene, and is not
  reached below 1.5 when only 5% does. For scale (step 16's power, privileged contexts): T2 had power 0.73 at sd 0.5
  and 1.00 at sd 1.0 with no irrelevant coordinates.

If only a small share of the feature variance follows the scene (0.05), no setting has much power; the probe (above)
is what shows which regime the real features are in. These figures hold for the simulated layout (a 2-d scene latent
against 20 equal irrelevant directions in 64 dimensions); the real features have 968 columns, at most 28 directions in
29 training rows, and an unknown spectrum, so they say how to read a result, not what power the real run has.

*Provenance of the power figures.* They ran on the uncommitted tree on caa2b43 (12:53-15:43 UTC, 2026-11-23). Changes
to `step17_g1b.py` after that touched only the constants D_PCA and LAM, the input loader, the report and `main()`, and
added the reported intervals; the functions the simulation calls (`pca_fit` to `u1_test`, except that `u1_parts` now
also returns its per-state values) are unchanged. The mutation checks were re-run on the committed files.

**What it cannot show.** 29 training states per fold is little for a critic with 50 x d interaction weights; a failure
may be about data, which D1 would add. The critic is linear in d components of mean-pooled features, which can wash out
object positions (the probe reports this). One checkpoint, four tasks, the base only; outcomes are deterministic per
GPU type, so the map and the features hold for Kaggle T4.

**Compute (estimate).** 124 feature episodes on Kaggle 2 x T4 in 120 one-state jobs, four at a time: one model load
per job dominates, about 1-1.5 h, plus about 0.8 h for the install and the wrapper check: about 2 h, one session
(`STOP_AT_H` 4). The analysis is CPU: 120 critic fits per copy, 1,001 copies (about 0.7 s per copy locally).

**Code.** `first_features.py` (the recorder; `tests/test_first_features.py`), `deep_noise_search.py --feature_dir`,
`step17_g1b.py` (the rule; `tests/test_step17_g1b.py`), `calibration/step17_power.py`,
`analyze_step17.py` (`tests/test_analyze_step17.py`) and `build_step17_notebook.py`
(`tests/test_build_step17_notebook.py`), which writes `kaggle_step17_features.ipynb` pinned to a clean commit.
Mutation checks (`week6/noise_reachability_step17/`): `step17_g1b.py` 122 of 143 killed, `analyze_step17.py` 52 of 59,
`first_features.py` 18 of 20; the real gaps among the survivors got tests and are killed in a re-check of their
functions, and the rest (tolerances, error-message text, JSON layout, argparse `required`) are listed with reasons in
`mutation_survivors.md`.

**Smoke run (local RTX 4090, one state, 2026-11-23; `week6/noise_reachability_step17/smoke_local.txt`).** The
notebook's command on 0/0 with ids 10000-10001, and id 10000 again without the recorder: the episode was the same
with and without it (success, 276 steps), both records had 968 values from 28 inferences, and ids 10000 and 10001 gave
bit-identical features. It checks that the code runs, not any rate; the 4090's row differs from step 16's T4 row
(279 steps), which is why the run is on Kaggle T4.

**Result (Kaggle, 2026-11-23/24; `week6/noise_reachability_step17_kaggle/`).** U1 does not pass: p ≤ 0.05 but D is
below 0. The feature check passed (120 of 120 states). Over 115 informative states, U1 is +0.0072 (stratified null
mean -0.0035, sd 0.0030), one-sided p 0.000999, the smallest 1,000 permutations can give, so the critic over the
policy's features ranks a state's ids above critics on shuffled features. D is -0.0083: the critic's top 5 ids beat
the ticket's by one success on 10 states, lose by one on 15 and tie on the rest. Reported intervals: U1 +0.0006 to
+0.0136, D -0.025 to +0.008. With the interaction switched off (a smoothed per-task ticket), U1 is +0.0033 and D
-0.0033, so about half of U1 comes from the smoothing, not the features. Per task (not tested), U1 is -0.008, +0.017,
+0.008 and +0.010 for tasks 0, 4, 6 and 7. Reading (fixed above): a scene signal reaches the features but does not
beat the ticket. ENEI reduces to the per-task ticket, and D1 is not run for it.

D's interval includes 0, so the critic is not shown to be worse than the ticket, only not better. Two descriptive
results, computed before U1 was read, point the same way. The same critic given step 16's privileged object poses
has D -0.003 [-0.027, +0.018] (`step17_describe.txt`). The features carry the poses only weakly: pooled probe Q^2 is
0.06-0.16, and 0.08 for the critic's 8 components, with task 0 weakest. "Power" above shows little power when only
about 5% of the feature variance follows the scene. The result therefore says that at 29 training states per task,
with mean-pooled first-observation features, no better choice than the ticket was found. It does not say that good
noise is independent of the scene. U1 ran on Kaggle CPU (`kaggle_step17_u1_cpu.ipynb` at `3bc5f30`, one BLAS thread,
31.2 min). Its point estimates match a local 3-permutation smoke run exactly.

## Step 18: is it the constancy of the noise, or only lower noise diversity? (mechanism M1, draft 2026-11-24)

*Fixed 2026-11-25 with 100 ids per state (the user's choice, given 45 Kaggle hours after the 2026-11-27 reset),
before any step-18 episode. Changes after a fresh-context review are listed under "Review".*

Mechanism M1 of the Stage 2 plan. Gate G1 failed at step 17, so the plan's fallback applies: a measurement paper,
whose Discussion says that the episode, not the chunk, is the unit of control. That rests on `repeat` (one noise held
for the whole episode) against `sampled` (steps 8 and 11) and on step 5b's prior arm (a `repeat` noise redrawn at every
inference solved 0 of 80 episodes). A constant noise also has less diversity than sampling. A reviewer can then say
that any lower-diversity noise would do as well, for example sampling at a lower temperature. Step 18 separates the
two with the noise processes of `noise_processes.py` (commit `ff332d3`) on resistant states where constant noise is
known to work. No training.

**Hypothesis.** Written before any step-18 episode. On these states, success comes from holding the noise constant,
not from lower noise diversity. Sampling at half the temperature (sigma 0.5) and a noise that drifts slowly (rho 0.9)
both succeed less often than the constant noise (rho 1). Expected: constant noise about 6% pooled (step 8's and 16's
rates, shrunk for selection); sigma 0.5 under 1%, near sampling; rho 0.9 under half of rho 1, since its correlation
with the first noise falls to 0.9^10 = 0.35 after 10 of an episode's up to 52 inferences.

**Conditions** (`deep_noise_search.py --family ...`; names from `noise_processes.family_label`):

| Condition | What every inference gets | Role |
|---|---|---|
| `repeat` (rho 1) | the id's `repeat` vector, the same at every inference | reference |
| `ar_repeat_rho0.9` | AR(1) from the id's `repeat` vector, corr 0.9 between inferences | tested |
| `scaled_sigma0.5` | fresh full noise times 0.5 | tested |
| `ar_repeat_rho0.5`, `ar_repeat_rho0` | AR(1) with corr 0.5, and a `repeat` vector redrawn each inference | reported |
| `scaled_sigma1` | fresh full noise (sampling, from the id's own stream) | reported |
| `zero` | the zero noise | reported |

**States, fixed now, by a rule (`calibration/step18_states.py`, output in
`week6/noise_reachability_step18/step18_states.txt`).** Candidates are the states of tasks 0, 4, 6 and 7 with at least
50 committed base-policy `sampled` episodes at a pooled rate under 1%, and at least 50 committed base-policy `repeat`
episodes on fresh ids (searched on that state, not carried from another state or replayed). The sources are steps 5a
(Colab), 7, 8, 9's random arm, 11, 15's base search and 16's map (Kaggle T4); adapters, replays, harness reruns,
pilots, step 9's library arm and step 17's reruns of step 16 are left out. 16 states qualify. Per task, the two with
the highest pooled `repeat` rate are taken (ties: more episodes, then the lower state; 4/11 and 4/18 tie at 0.030
and 4/11 has more episodes):

| i | State | `repeat`, fresh ids | `sampled` |
|---|---|---|---|
| 0 | 0/8 | 16/120 (0.133) | 0/70 |
| 1 | 0/6 | 12/120 (0.100) | 0/70 |
| 2 | 4/26 | 4/100 (0.040) | 0/82 |
| 3 | 4/11 | 6/200 (0.030) | 0/182 |
| 4 | 6/12 | 8/200 (0.040) | 1/182 |
| 5 | 6/8 | 15/420 (0.036) | 2/370 |
| 6 | 7/33 | 25/150 (0.167) | 0/182 |
| 7 | 7/47 | 6/50 (0.120) | 0/82 |

These counts are the power's input only. The selection uses `repeat` outcomes, so the rates are biased upwards; step
18 measures every condition on fresh ids. Its claim is about states where constant noise is known to work, which is
where the mechanism is in question.

**Protocol (Kaggle 2 x T4, the step-16 stack: `lerobot/smolvla_libero` at `a24f1f3804`, `n_action_steps=10`, 520
steps, hard resets).**

- *Ids.* State i (the table's i) has ids 20000 + 200i + j, j = 0-99, used by no earlier step
  (they used ids up to 10049). Episode seed 1000 + id, as before. Each state has its own ids, so pooled episodes are
  independent across states (step 16 showed a noise's success is shared within a task). Within a state every
  condition uses the same ids: rho 0.9, 0.5 and 0 start from the id's `repeat` vector, so their first inference equals
  `repeat`'s.
- *Episodes.* `repeat`, `ar_repeat_rho0.9` and `scaled_sigma0.5`: j = 0-99 on every state (800 each). The reported
  `ar_repeat_rho0.5`, `ar_repeat_rho0` and `scaled_sigma1`: j = 0-19 (160 each). `zero`: j = 0 and 1 (16; the zero
  noise does not depend on the id, so the two must agree). One process runs one block of at most 10 ids of one
  condition on one state (`task_<t>/<condition>/state<s>_block<b>/`, 296 jobs); blocks run in order, so a session stopped at
  its deadline leaves the conditions with nearly equal counts. The rule is read only when every episode is in.
- *Harness, first, stops the run.* Per state, one committed success and one committed failure of `repeat` on Kaggle T4,
  rerun as `--family ar_repeat --rho 1` (the new code path, bit-identical to `repeat` by `check_noise_processes.py`):
  0/8 ids 10000 (success, 424 steps) and 10001 (failure); 0/6 10009 (449) and 10000; 4/11 10010 (234) and 10000; 4/26
  10033 (220) and 10000; 6/8 10037 (249) and 10000; 6/12 10018 (231) and 10000 (step 16's map); 7/33 1459 (327) and
  1450 (step 8); 7/47 6007 (251) and 6000 (step 9). Both rows must reproduce success and steps exactly. In the first
  session a state that differs is dropped from every condition, and fewer than 7 of 8 states reproducing stops the
  run. Every later session reruns the 16 episodes in its own folder (`harness/session<k>/`) before any episode; a kept
  state that no longer reproduces, or a package set other than the first session's, stops the run (16 episodes per
  session).

**Rule (`analyze_step18.rule`).** Pooled over the kept states, equal episodes per condition.

- *Gate:* `repeat` succeeds at least 10 times pooled, or nothing is read.
- *Tests:* `repeat` above `scaled_sigma0.5`, and `repeat` above `ar_repeat_rho0.9`: one-sided Fisher exact tests on
  pooled counts, Holm over the two at 0.05. A pass is "below constant noise".
- *Keeps half:* with rare successes and equal episodes per state, a condition's share of the pair's pooled successes is
  Binomial(total, theta / (1 + theta)) given the total, where theta is the condition's rate over `repeat`'s on every
  state. The two-sided 95% Clopper-Pearson interval on that share gives one on theta (approximate: exact for Poisson
  counts). The condition "keeps half" when the interval's lower end is above 0.5.

**Reading, fixed now** (`analyze_step18.overall_reading`), in this order:

- *The harness stopped the run, or the gate failed:* not read.
- *sigma 0.5 keeps half and is not below:* **lower diversity.** Sampling at half the temperature keeps at least half
  of constant noise's rate, so "constancy" becomes "lower noise diversity" and the Discussion heading changes (the
  plan's falsifier).
- *sigma 0.5 is below and keeps half:* **partly lower diversity**, stated with the ratio interval.
- *sigma 0.5 neither:* **not resolved**, with the intervals.
- *sigma 0.5 below, rho 0.9 below and not keeping half:* **constancy.** Both lower-temperature sampling and a slowly
  drifting noise succeed less than a constant noise.
- *sigma 0.5 below, rho 0.9 keeps half:* **persistence.** A noise that changes slowly is enough; exact constancy is not
  needed.
- *sigma 0.5 below, rho 0.9 neither:* **not lower diversity**; the drifting noise is not resolved.

*Reported, not part of the rule:* per state and condition, the counts with exact 95% intervals; the ratio interval of
every condition; the paired one-sided McNemar of `repeat` against `ar_repeat_rho0.9` (shared ids and first noise) as a
cross-check; rho 0 against `scaled_sigma1` (the redrawn `repeat` form against the redrawn full form, both at full
temperature); success against rho over 0, 0.5, 0.9 and 1 (j = 0-19, where all four ran); and `zero`'s outcome per
state, with whether its two episodes agree.

**Power (`calibration/step18_power.py`; Monte Carlo with the rule's own code, 1,000 simulations per cell, seed 18;
estimates, local CPU, output in `week6/noise_reachability_step18/step18_power.txt`).** Each state's `repeat` rate is its
pooled count above times a shrink factor for the selection (1.0, 0.7 or 0.5, a guess, so a range; pooled 8.3%, 5.8%,
4.2%). A tested condition succeeds at theta times that rate on every state. Ranges are over the other condition's
theta. With 100 ids per state (800 per condition), at shrink 0.7: sigma 0.5 is shown below with probability 0.79-0.83
at theta 0.5 and 0.997-1.00 at theta 0.25, and keeps half with probability 0.90-0.91 at theta 1; rho 0.9 is below with
0.78-0.87 at theta 0.5 and keeps half with 0.89-0.91 at theta 1. At shrink 1.0 the same four figures are 0.93-0.98; at
shrink 0.5, 0.60-0.79. With 75 ids per state at shrink 0.7 they fall to 0.65-0.81, and with 50 to 0.45-0.63. At
theta 0.75 no setting tells the two apart well (sigma 0.5 below 0.23-0.34 and keeps half 0.35-0.38 at 100 ids and
shrink 0.7), so a result there will often be "not resolved". Level: at equal rates "below" passes in 0.016-0.040 of
simulations for sigma 0.5 and on average 0.032 for rho 0.9 (largest 0.056 of 45 cells; standard error about 0.007 per
cell); at theta 0.5 "keeps half" passes in 0.003-0.025. The gate passes in at least 0.999 of simulations except at 50
ids and shrink 0.5 (0.97). The simulation draws every condition's episodes independently. In the run, `repeat` and rho
0.9 share ids and their first noise, so their outcomes are positively correlated; the unpaired Fisher test and the
ratio interval then stay valid but conservative, and the paired McNemar is reported beside them. Command: `python3 -S
noise_reachability/calibration/step18_power.py --sims 1000 --seed 18`.

**What it cannot show.** One checkpoint and eight states chosen because constant noise works there, so a result is
about those states, not about resistant states in general. sigma 0.5 lowers the temperature of the full noise, while
the rho family keeps `repeat`'s form (one 32-vector along the chunk); rho 0 against `scaled_sigma1` is reported to show
how much the form matters at full temperature, but there is no low-temperature `repeat`-form condition. Other
schedules (a noise held for part of the episode, or redrawn every few inferences) are not tested.

**Compute (estimate).** 2,912 episodes: 2,400 tested, 480 reported, 16 `zero`, 16 harness (plus 16 per later
session). Most episodes on these
states fail and run the full 520 steps, so at step 9's rate (662 episodes in 3.9 h, about 170 per hour) they take
about 17 h on Kaggle 2 x T4, plus about 0.8 h of install and checks per session: two sessions (`STOP_AT_H` 11), the
second resuming from the first's output.

**Code.** `analyze_step18.py` (the rule, the harness gate, provenance, the report; `tests/test_analyze_step18.py`),
`calibration/step18_states.py` (the states), `calibration/step18_power.py`, and `build_step18_notebook.py`
(`tests/test_build_step18_notebook.py`), which writes `kaggle_step18_mechanism.ipynb` pinned to a clean commit. Before
the run the notebook checks `check_step5a.py` and `check_noise_processes.py` on each task's real model.
Mutation check of `analyze_step18.py` (`week6/noise_reachability_step18/`): 113 of 135 killed; tests were added for
the survivors that could change a number or let a wrong run through, and a re-check of those functions kills 68 of 72.
The four left (and one in `check_settings`) are listed with reasons in `mutation_survivors.md`. After the review's
fix the changed harness and settings functions were checked again: 43 of 46 killed, the three left equivalent (same
file).

**Smoke run (local RTX 4090, 2026-11-25; `week6/noise_reachability_step18/smoke_local.txt`).** The notebook's commands
on 4/26: `check_noise_processes.py` (all checks pass, rho 1 equals `repeat` bit for bit at three inferences), the
harness (`--family ar_repeat --rho 1`, ids 10000 and 10033), `zero` on two ids and `scaled --sigma 0.5` on one. All ran,
wrote their rows and provenance with the expected family, rho, sigma and ids. It checks that the code runs, not any
rate: id 10033 failed on the 4090 where it succeeded on Kaggle T4, as outcomes differ between GPU types.

**Review (fresh context, 2026-11-25), before the run.** No blocker. One major finding, fixed: the harness ran only in
the first session, so a second session on a changed stack (for example another torch build) would have been caught
only by the final analysis, after its episodes; every session now reruns it and is checked against the first. Minor,
fixed: one folder per state and block (each provenance record belongs to one process); the power command is recorded
and the script's default matches it; the independence assumption of the power is stated; tests added for a wrong
task or state in a block folder, a wrong rho in the harness, the real parser's settings against their folders, and
rho 0.9 both below and keeping half.

**Result (Kaggle, 2026-11-25/29; `week6/noise_reachability_step18_kaggle/`).** Reading: **persistence**. The
harness reproduced on 8 of 8 states in both sessions, and all 2,896 episodes are in. Pooled, `repeat` 50/800 (6.2%),
`ar_repeat_rho0.9` 42/800 (5.2%; one-sided Fisher p 0.226, not below; rate ratio 0.54-1.29, keeps half) and
`scaled_sigma0.5` 1/800 (0.1%; p 1.1e-14, below; ratio 0.00-0.12). Lower-temperature sampling succeeds less, so lower
noise diversity does not explain constant noise's gain; a slowly drifting noise does about as well, so exact constancy
is not needed. The hypothesis held for sigma 0.5, not for rho 0.9. Reported: redrawing the noise at every inference
solves 1 of 160 in both forms (rho 0, sigma 1) against `repeat`'s 9; rho 0.5 also solves 9 of 160 (ratio 0.35-2.84),
so how long the noise must persist is not resolved; `zero` 0/16. Paired McNemar of `repeat` against rho 0.9: p 0.208.

## Compute

Kaggle 2 x T4 (45 h a week) for base-policy evaluations, Colab A100 (50 h a month) for steps 2-4. At
`n_action_steps=10` the 12 weak-task runs of step 0 (120 episodes) took 32 minutes on Kaggle and all 10 tasks
65 minutes (`week6/noise_reachability_step0_kaggle/`).

| Step | Where | Estimate |
|---|---|---|
| 0 | Kaggle | done: about 2 h over three versions |
| 1 | Kaggle | done: 170 min (seeds 3-15) and 16 min (repeat), plus 9.6 h lost to a version at the wrong setting |
| 2 | Colab A100 | done: 600 (selection) + 300 (report) episodes, one process per task in parallel; the last processes started 82 and 37 minutes after launch |
| 3 | Colab A100 | done: 1,500 training episodes x 2 tasks in parallel (episode time summed to 13.7 h and 15.9 h), then 120 evaluation episodes; launched 2026-10-27 14:13 UTC, last evaluation process started 2026-10-28 09:18 UTC, including a disconnect of about 2 h |
| 3b | Kaggle 2 x T4 | done: 1,000 base episodes in 4 streams (3.9-4.0 h of episode time per stream, two streams per T4), then 6 critic fits; launched 2026-10-28 19:51 UTC, analysis at 2026-10-29 00:13 UTC |
| 4 | Kaggle 2 x T4 | estimate: 120 collection episodes, 6 x 2,000 LoRA steps, 1,280 evaluation episodes (roughly 5-7 h of evaluation); two sessions |
| 6 | Kaggle 2 x T4 | done: 1,280 evaluation episodes, about 5.9 h, one session |
| 5a | Colab A100 | done: 1,219 episodes after the pilot on 4 processes; first record 2026-10-30 22:04 UTC, last process started 2026-10-31 01:52 UTC |
| 5b | Colab A100 | done: 111 epochs, 840 evaluation episodes, two sessions (lost at 97 epochs); about 110 compute units is an estimate |
| 7 | Kaggle 2 x T4 | done: 1,095 episodes, 6.0 h between first and last provenance records, one session |
| 8 | Kaggle 2 x T4 | done: 3,172 episodes, 10.3 h and 5.9 h between first and last provenance records, two sessions |
| 9 | Kaggle 2 x T4 | done: 662 episodes, 3.9 h between first and last provenance records, one session |
| 10 | Kaggle 2 x T4 | estimate: 2,940 episodes and 12 adapters, about 32 h over four sessions |
| 11 | Kaggle 2 x T4 | done: 520 episodes, 2.9 h between first and last provenance records, one session |
| 12 | Kaggle 2 x T4 | done: 2,236 episodes and 9 adapters over three sessions (10.8 h, 10.8 h and 6.8 h between first and last provenance records) |
| 16 | Kaggle 2 x T4 | done: 120 scene checks, 12 harness and 6,000 map episodes, three sessions (10.8 h, 10.8 h and 7.0 h between first and last provenance records) |
| 17 | Kaggle 2 x T4, then Kaggle CPU | done: 124 feature episodes in one session (1.1 h between first and last provenance records); test U1 31.2 min on CPU |
| 18 | Kaggle 2 x T4 | done: 2,896 episodes and 32 harness episodes over two sessions (10.7 h and 4.6 h between first and last provenance records) |
| 19 | Kaggle 2 x T4 | done: 1,600 episodes and 16 harness episodes in one session (9.0 h between first and last provenance records) |
| 20 | Kaggle 2 x T4 | done: 1,200 episodes and 16 harness episodes in one session (6.1 h between first and last provenance records) |

## Files

- `run_step0_action_steps.sh`: step 0 on a Colab or local GPU (`N_ACTION_STEPS`, `OUT_DIR`).
- `compare_action_steps.py`: step-0 comparison and decision against the `n_action_steps=1` run.
- `reachability.py`: step-1 pass@k per init state, headroom, systematic states and the repeat check.
- `heldout_headroom.py`: step 1's headroom with the seed chosen on the task's other states (leave one out).
- `paper_tables.py`: the paper's result tables, regenerated from the committed result files into `paper_tables/` (with `tables.json`: input sha256, command, commit); `tests/test_paper_tables.py` fails if a committed table no longer matches.
- `noise_selection.py`: step-2 selectors (scores, and the wrapper around SmolVLA's `sample_actions`).
- `eval_noise_selection.py`, `run_step2_noise_selection.sh`: step-2 paired evaluation (`STAGE=select|report`,
  `SMOKE=1`); `colab_step2_noise_selection.ipynb` runs it on Colab.
- `analyze_step2.py`: step-2 selection rule and report.
- `noise_sac.py` (actor, critics, replay, transitions), `noise_steering.py` (the wrapper that lets the actor
  choose the noise), `train_noise_sac.py` and `run_step3_noise_sac.sh`: step-3 training and paired evaluation;
  `check_step3_steering.py`: the real-model checks; `colab_step3_noise_sac.ipynb` runs it all on Colab;
  `analyze_step3.py`: step-3 report.
- `analyze_noise_signal.py`: step-3b critics, action AUC and decision; `kaggle_step3b_noise_signal.ipynb` runs the
  collection and the analysis on Kaggle; `calibration/step3b_null_calibration.py`: the intervals' false-positive check.
- `analyze_step4.py`: step-4 comparisons and decision; `demo_episodes.py`: arm C's task-0 demonstrations from
  `lerobot/libero` in `self_filtered_bc`'s episode format (trained with `self_filtered_bc.py --val_demo_every 5`);
  `check_step4.py`: the real-model checks; `kaggle_step4_weight_update.ipynb` (built by `build_step4_notebook.py`)
  runs checks, collection, training, evaluation and the analysis on Kaggle, resuming across sessions.
- `deep_noise_search.py`: step-5a episodes (fixed-noise wrapper, families, confirmation); `check_step5a.py`: the
  real-model checks; `analyze_step5a.py`: pilot choice, classes and decision; `run_step5a_deep_noise.sh`: the exact
  commands; `colab_step5a_deep_noise.ipynb` (built by `build_step5a_notebook.py`) runs it all on Colab.
- `noise_awr.py`: step-5b actor, value model, returns, replay; `train_noise_awr.py`: collection, update, evaluation;
  `noise_steering.py` (`install_repeated`): the repeated noise; `check_step5b.py`: the real-model checks;
  `analyze_step5b.py`: gates and decision; `run_step5b_noise_awr.sh`: the exact commands;
  `colab_step5b_noise_awr.ipynb` (built by `build_step5b_notebook.py`) runs it all on Colab.
- `analyze_step6.py`: step-6 groups, harness, permutation test and reading; `kaggle_step6_replication.ipynb` (built by
  `build_step6_notebook.py`, from step 4's notebook cells) runs the evaluation and the analysis on Kaggle.
- `analyze_step7.py`: step-7 gates, rate test and reading; `kaggle_step7_deep_noise.ipynb` (built by
  `build_step7_notebook.py`, from step 6's notebook) runs `deep_noise_search.py` on Kaggle.
- `analyze_step8.py`: step-8 gates, screen, selection, the two tests and reading; `check_scene.py`: the scene check;
  `kaggle_step8_resistant_states.ipynb` (built by `build_step8_notebook.py`, from step 7's notebook) runs them on Kaggle.
- `analyze_step9.py`: step-9 harness gate, the jobs, the exact permutation test and reading;
  `kaggle_step9_retrieval.ipynb` (built by `build_step9_notebook.py`, from step 8's notebook) runs it on Kaggle;
  `calibration/step9_power.py`: the power table.
- `analyze_step10.py`: step-10 replay list, provenance, harness gate, tests 1 and 2 and reading;
  `kaggle_step10_learn_from_noise.ipynb` (built by `build_step10_notebook.py`) runs replays (`deep_noise_search.py
  --record_dir`), training and evaluation (`self_filtered_bc/self_filtered_bc.py`) on Kaggle over several sessions.
- `analyze_step11.py`: step-11 harness gate, jobs, the pairing with step 9's committed `repeat` arm, tests A and B and
  reading; `kaggle_step11_replication.ipynb` (built by `build_step11_notebook.py`) runs it on Kaggle.
- `analyze_step13.py`: step-13 harness per session, provenance per folder (T4 only), R7 = N7 by the weights' sha256,
  the two-sided tests for N and R against the base and reading; `colab_step13_unseen_states.ipynb` (built by
  `build_step13_notebook.py`) runs it on Colab T4; `calibration/step13_power.py`: the power table.
- `analyze_step14.py`: step-14 harness gate, provenance per folder, L's training set against R's, tests A and B
  and reading; `kaggle_step14_dilution.ipynb` (built by `build_step14_notebook.py`) runs it on Kaggle;
  `calibration/step14_power.py`: the power table.
- `analyze_step16.py`: step-16 provenance per folder, harness gate, scene checks, the complete parts, part 1's gate
  and the table; `kaggle_step16_crossed_map.ipynb` (built by `build_step16_notebook.py`) runs it on Kaggle;
  `step16_g1.py`: tests T1 and T2 on the finished table, locally, with `step16_contexts.json` (LIBERO init-state
  contexts); `step16_describe.py`: descriptive breakdown of T2 (per-task AUROCs, the null's spread);
  `calibration/step16_power.py`: the power table.
- `first_features.py`: step 17's recorder of the first inference's prefix features (`deep_noise_search.py
  --feature_dir`); `analyze_step17.py`: step-17 provenance, the feature check against step 16's committed rows and the
  features file; `kaggle_step17_features.ipynb` (built by `build_step17_notebook.py`) runs it on Kaggle;
  `step17_g1b.py`: test U1 on the features, locally; `calibration/step17_power.py`: its power, level and the choice of
  d and lambda.
- `analyze_step18.py`: step 18's (M1) rule, harness gate and report; `kaggle_step18_mechanism.ipynb` (built by
  `build_step18_notebook.py`) runs it on Kaggle; `calibration/step18_states.py` chooses its states from committed
  episodes, `calibration/step18_power.py` its power.
- `analyze_colab_t4_check.py`, `colab_t4_check.ipynb` (built by `build_colab_t4_check_notebook.py`): the Colab T4
  check (does a Colab T4 reproduce 24 Kaggle T4 episodes of step 10 exactly).
- `analyze_step12.py`: step-12 state selection from step 10's report, harness gate (round 1's adapter against step
  10's own episodes), provenance per folder, test 1 and reading; `kaggle_step12_expert_iteration.ipynb` (built by
  `build_step12_notebook.py`) runs it on Kaggle. `deep_noise_search.py --lora_dir` searches with an adapter attached.
  `week6/noise_reachability_step12_kaggle/check_step12_session.py` checks one session's zip before the run is
  finished (no evaluation success read).

## Status

Steps 0, 1 and 2 done (above); step 2 is a negative result. Step 3 ran on Colab and failed as a test: the
critic diverged (above). Step 3b (whether a Monte Carlo critic can tell the base's own noises apart) ran on
Kaggle and is not read: its shuffled-noise control was biased (above). Step 4 ran on Kaggle (above, 2026-10-31): negative, no arm meets the hypothesis. Step 5a ran on Colab (above, 2026-10-31): "mostly reachable", all 5 systematic states reached by fixed noises, none by
sampled noise. Step 5b ran on Colab (above, 2026-11-01): no reading on transfer, the learner did not learn at this budget. Step 6 ran on Kaggle (above, 2026-11-01): the labels hold; B's gain was not informative. Step 7 ran on Kaggle (above, 2026-11-02): existence only, `repeat` did not beat `sampled`, and on two of the three states sampling also solved the state. Step 8 ran on Kaggle (above, 2026-11-03): both tests pass, `repeat` beats `sampled` on 6/8 and on four unlabelled states chosen in advance, pooled. Step 9 ran on Kaggle (above, 2026-11-03): not shown, the library did not beat fresh noises pooled (p 0.408); exploratory, it helped on 0/14 and hurt on task 7. Step 10 ran on Kaggle (above, 2026-11-04/08): both tests pass, N learns the trained states (37-43% against the base 0.5%) and beats A on task 0; it transfers to task 0's held-out states but not to those of tasks 6 and 7. Step 11 ran on Kaggle (above, 2026-11-08): replicated, fixed noise beats sampling on step 9's eight states (p 3.4e-5) and without task 7 (p 0.018). Step 12 ran on Kaggle (above, 2026-11-08/14): test 1 passes, a second round of search and training beats the first on the states it left weak in 3/3 seeds (+10.6 points pooled); no transfer to the held-out states, and on round 1's best state 0/8 R was below N in every seed (R 32 against N 41 of 48, pooled). Step 16 ran on Kaggle (above, 2026-11-21/22): T1 and T2 pass, a noise's success is shared within a task and a scene-dependent component exists, but near neighbours rank ids no better than the per-task ticket in absolute terms. Step 17 ran on Kaggle (above, 2026-11-23/24): U1 does not pass, a critic over the policy's features beats the shuffled-feature null (p 0.001) but not the per-task ticket (D -0.008); ENEI reduces to the ticket and D1 is not run for it. Step 18 ran on Kaggle (above, 2026-11-25/29): persistence, sampling at half the temperature succeeds less than constant noise (1 against 50 of 800, p 1.1e-14) but a noise drifting with correlation 0.9 keeps half its rate (42 of 800), so lower diversity does not explain the gain. Step 19 ran on Kaggle (below, 2026-12-02): not noise-specific, a constant arm offset of matched size found by search solves 55 of 800 against constant noise's 50 (ratio 0.74-1.65), so the claim narrows to a persistent perturbation found by search. Step 20 ran on Kaggle (below, 2026-12-03/04): not shown that the offset must persist, a redrawn arm offset solves 19 of 400 against the constant offset's 25 (stratified p 0.219, ratio 0.40-1.44). Stage 2 S2 ran on Kaggle (below, 2026-12-10): T1 passes, on held-out states that sampling never solved in 32 tries (five, all of task 0) fresh constant noise solves 13 of 200 against sampling's 0 (p 9.25e-05); the per-task ticket 22 and the constant offset 5 are interval readings only.

Before step 0 ran, smoke tests on the local RTX 4090 (shared with another job), one episode each of task 0,
seed 0, init state 0: `n_action_steps=10` through `evaluate_all.py` and `n_action_steps=50` through
`run_step0_action_steps.sh` (`SMOKE=1`). Both ran the full 520 steps with the setting applied (it appears in
the policy config printed in `eval.log`) and failed, about 3 minutes each including the model load. They
check that the setting runs, not its success rate.

## Step 19: does a constant *action* offset, found by search, reach the same states? (action-space control, design 2026-12-02)

*Fixed 2026-12-02, before any step-19 episode, after a referee-style review of the RSS draft (main_v6). The offset
size comes from a calibration that uses no episode outcome (below).*

Steps 5a, 8, 11 and 18 show that a noise held constant for the episode, found by search, solves states that sampling
never solves. A referee's first objection: with about 1,600 noise dimensions per chunk held for the episode, a constant
noise acts like a persistent open-loop bias, and a search over *any* persistent perturbation might find successes as
often. Then the claim would be about persistent perturbations found by search, not about the policy's noise. Step 19
replaces the constant noise by a constant offset on the executed actions, of matched size, on step 18's states, and
compares it with step 18's constant noise.

**Hypothesis.** Written before any step-19 episode. A constant action offset whose size per dimension matches the
episode-constant action shift that a `repeat` noise induces succeeds less often than a constant noise on these states
(expected: under half of `repeat`'s 6.25%, near sampling's rate), because the noise changes the action chunk through the
policy's own flow (state-dependent, within its action manifold), while a fixed offset does not adapt to the scene.

**Conditions** (`deep_noise_search.py --family sampled --action_offset_scale c`; `action_offset.py`): the base policy
with ordinary sampled noise, and one offset added to every executed action of the episode (environment units, all 7
dimensions, before the environment clips): `a_t + c * ACTION_STD * xi_k`, xi_k ~ N(0, I_7) from the id's own generator
(seed 60,000,000 + k). The same id gives the same direction at both scales. *In effect an arm-only offset:* robosuite's
Panda gripper reads only the sign of the gripper action (`panda_gripper.py`, `np.sign(action)`), and the base's
gripper actions sit near +-1 (|a| >= 0.98 at every step of an archived step-10 episode), so a gripper offset of
0.08-0.15 never changes what the gripper does. The control therefore asks whether a constant offset on the 6 arm
dimensions substitutes for the noise; the noise can also shift *when* the gripper opens or closes, which no additive
constant can copy (see "What it cannot show").

| Condition | c | Ids per state |
|---|---|---|
| `sampled_offset1` | 1 (matched) | 100 |
| `sampled_offset2` | 2 (twice the matched size, in case the match is off or the search needs larger moves) | 100 |

**Matching the size (`calibration/step19_offset_scale.py`, local RTX 4090, before the protocol was fixed).** Per state,
one base episode with sampled noise (episode seed 91,000) records the observation of every second inference. At each
recorded observation the base computes its 10 executed actions under 16 `repeat` noises (ids 90000-90015) and 16 fresh
full noises (`full` ids 90000-90015, standing in for sampling). The shift of a `repeat` id is its mean, over the
observations and the 10 steps, of its actions minus the fresh-noise mean: the part of its effect that is the same all
episode. ACTION_STD per dimension is the root mean square over the 8 states of the std over ids of that shift. No episode
outcome is used. Two approximations: each id's shift is a mean over 26 observations x 10 steps, so leftover
per-observation variation slightly inflates the spread over ids; and the 16 `repeat` ids share a small common z shift
(per-state means -0.016 on average) that a zero-mean offset leaves out (the RMS including it would be 0.050 for z, not
0.047). The gripper values are inert (above). Result: `week6/noise_reachability_step19/calibration/offset_scale.json`, copied into
`action_offset.ACTION_STD` (a test checks the two agree): x 0.0403, y 0.0190, z 0.0467, rx 0.0030, ry 0.0064, rz 0.0057, gripper 0.0768 (environment units; per state the 7 values and sampling's per-step spread are in the same file). Per state the gripper value varies most (0.007 on 7/47 to 0.150 on 6/8).

**States, ids, reference.** Step 18's eight states (0/8, 0/6, 4/26, 4/11, 6/12, 6/8, 7/33, 7/47). State i (step 18's
order) has ids 30000 + 200i + j, j = 0-99, used by no earlier step; episode seed 1000 + id. The reference is step 18's
committed `repeat` on the same states (100 fresh ids each, 50 of 800; `step18_report.txt.json`, sha256 checked), on the
same Kaggle T4 stack, which the harness confirms. It is not rerun: a concurrent arm would cost about 4.7 h.

- *Harness, first, stops the run* (as step 18): per state the two committed `repeat` episodes that step 18's harness
  reran (one success, one failure; from steps 16, 8 and 9, `analyze_step18.HARNESS`), rerun as `--family repeat --action_offset_scale 0` (the new code path with a zero offset). Both must
  reproduce success and steps exactly; a state that does not is dropped from both conditions and from the reference;
  fewer than 7 of 8 stops the run. Every later session reruns them first and must reproduce every kept state.
- *Episodes.* 100 ids x 8 states x 2 scales = 1,600, in blocks of 10 ids (160 jobs), blocks in order. The rule is read
  only when every episode is in.

**Rule (`analyze_step19.rule`).** Pooled over the kept states, the reference restricted to the same states.

- *Gate:* the reference has at least 10 successes (it has 50 on all eight).
- *Tests:* per scale, `repeat` above the offset condition: one-sided Fisher exact, Holm over the two at 0.05. A pass is
  "below constant noise".
- *Keeps half:* step 18's rate-ratio interval (`analyze_step18.ratio_interval`); lower end above 0.5.

**Reading, fixed now** (`analyze_step19.overall_reading`), in this order:

- *The harness stopped the run:* not read.
- *Either scale keeps half and is not below:* **not noise-specific.** A constant action offset found by search reaches
  these states about as often as a constant noise; the paper's claim narrows to "a persistent perturbation found by
  search", and its Discussion says so.
- *Both scales below:* **noise-specific** (or, if one keeps more than half while below, **noise helps more**, with the
  ratio intervals). The paper can say that a matched constant action offset does not substitute for the noise.
- *One scale below, the other neither:* **partly noise-specific**, with the intervals.
- *Neither below nor keeping half:* **not resolved**, with the intervals.

*Reported, not part of the rule:* per-state counts against step 18's `repeat`; exact intervals; scale 2 against scale 1
on the same ids (two-sided McNemar).

**Power (`calibration/step19_power.py`, exact over the offset arm's binomial count with the reference fixed at 50/800;
per-state differences ignored; `week6/noise_reachability_step19/step19_power.txt`).** One scale at Holm's first level
(0.025): an offset at half of constant noise's rate (3.1%) is shown below with probability 0.90, at a quarter with
1.00; at equal rates it keeps half with probability 0.94 and is wrongly "below" with 0.002. At three quarters (4.7%) the
rule is often unresolved (below 0.16, keeps half 0.36).

**What it cannot show.** One offset form (constant, Gaussian, diagonal, matched per dimension, in effect on the arm
only), two sizes and eight states chosen because constant noise works there. A "noise-specific" reading may come from
the noise changing gripper timing, which the offset cannot do; the paper must say the control is an arm offset. A non-constant or state-dependent action perturbation is not tested,
and a "noise-specific" reading does not say which property of the noise (its passage through the flow, its dimension)
matters. The reference ran in an earlier session on the same stack; the harness, not a concurrent arm, establishes that
the stack is the same.

**Compute (estimate).** 1,600 episodes plus 16 harness episodes per session. Most fail and run 520 steps, so at
about 170 per hour on Kaggle 2 x T4 about 9.5 h, plus about 0.8 h of install and checks: one session at `STOP_AT_H`
11 if the rate holds, else a second resuming from the first's output.

**Code.** `action_offset.py` (`tests/test_action_offset.py`), `deep_noise_search.py --action_offset_scale`,
`calibration/step19_offset_scale.py`, `calibration/step19_power.py`, `analyze_step19.py` (`tests/test_analyze_step19.py`)
and `build_step19_notebook.py` (`tests/test_build_step19_notebook.py`), which writes `kaggle_step19_action_offset.ipynb`
pinned to a clean commit.

**Result (Kaggle, 2026-12-02, one session; `week6/noise_reachability_step19_kaggle/`).** Reading: **not
noise-specific**. The harness reproduced on 8 of 8 states, and all 1,600 episodes are in. Pooled, against step 18's
`repeat` 50/800 (6.2%): `sampled_offset1` 55/800 (6.9%; one-sided Fisher p 0.728, not below; rate ratio 0.74-1.65,
keeps half) and `sampled_offset2` 35/800 (4.4%; p 0.0591, not below under Holm; ratio 0.44-1.10, not resolved). A
constant arm offset of matched size, found by search, reaches these states about as often as a constant noise, so the
paper's claim narrows to a persistent perturbation found by search. The hypothesis (offset under half of `repeat`) is
not supported. Reported: scale 2 against scale 1 on the same ids, 29 against 49 only-successes (two-sided McNemar
p 0.031); per state the offset is lower on 4/26 (1 of 100 at both scales against 8) and higher on 4/11 and 6/8.

## Stage 2 S0: stratified re-analysis of the pooled tests (no new episodes, 2026-12-03)

*Reported, not a new rule: every registered reading stands.* Steps 8, 11, 18 and 19 pooled their episodes over states
and ran one Fisher test. When one state carries most successes (step 8's 7/33: 25 of test 2's 38), a reader can take a
pooled result for a result about that state. `stage2_s0_stratified.py` reads the committed report JSONs (sha256 in its
output), recomputes each registered pooled one-sided Fisher p and stops unless it reproduces the committed value, then
adds the exact stratified test over states (the exact one-sided Cochran-Mantel-Haenszel test: conditional on every
state's margins, the sum of group 1's successes; `stratified_tests.py`), the Mantel-Haenszel odds ratio, the largest
state's share of group 1's successes, and the stratified p with each state left out. Output:
`week6/stage2_s0/stratified.txt` (+ `.json`).

| Test | Pooled (registered) p | Exact stratified p | MH OR | Largest share | Largest p leaving one state out |
|---|---|---|---|---|---|
| E8 test 1, 6/8 (one state) | 0.0184 | 0.0184 | 5.14 | 6/8 100% | |
| E8 test 2, four states | 4.1e-11 | 2.46e-11 | 39.8 | 7/33 66% | 0.00084 (without 7/33) |
| E11 test A, eight states | 3.43e-05 | 2.98e-05 | 8.41 | 7/38 30% | 0.0010 (without 7/47) |
| E11 test B, six states | 0.0184 | 0.0177 | 5.35 | 0/14 40% | 0.085 (without 4/26) |
| E18 `repeat` above `scaled_sigma0.5` | 1.1e-14 | 9.6e-15 | 54.3 | 0/6 24% | 4.3e-11 (without 0/6) |
| E18 `repeat` above `ar_repeat_rho0.9` | 0.226 | 0.224 | 1.21 | 0/6 24% | 0.36 (without 6/12) |
| E19 `repeat` above `sampled_offset1` | 0.728 | 0.728 | 0.90 | 0/6 24% | 0.92 (without 4/26) |
| E19 `repeat` above `sampled_offset2` | 0.0591 | 0.0588 | 1.46 | 0/6 24% | 0.20 (without 4/26) |

**Reading.** Stratifying by state changes no registered conclusion: every stratified p is on the same side of every
threshold as the pooled one (it is lower than the pooled p in the strongest tests, e.g. 2.5e-11 against 4.1e-11 in E8
test 2). E8 test 2 is not a 7/33 result: without 7/33 the stratified p is 0.00084 and `repeat` is above `sampled` on
all four states. One result is fragile: E11 test B (p 0.018, the six states of tasks 0, 4 and 6) rises to 0.085 without
4/26, and two of its six states have no success in either family. Test A survives every single-state removal
(largest 0.0010). The submitted paper states both tests as passing; the Stage 2 paper should add that test B rests on
4/26. E11's episodes are paired by id; the registered test, and this one, treat them
as independent.

**Other S0 items (Stage 2 plan), status.** Replay rate by machine is already reported (73 of 73 on T4, 30 of 49 on A100;
paper Sec. IV-B). The held-out oracle in Gao's form is `heldout_headroom.py` (paper Sec. IV-A). A cross-experiment
register of every test, and Keller et al.'s variance decomposition on the existing rollouts, are not done yet.

**Code.** `stratified_tests.py` (`tests/test_stratified_tests.py`: one stratum equals scipy's Fisher test; several
strata equal enumeration over every table, including strata where group 1 has a floor; Simpson's-paradox case; edge
strata) and `stage2_s0_stratified.py` (`tests/test_stage2_s0_stratified.py`: the eight registered p-values reproduce;
swapped or dropped strata are refused). Mutation checks (`tools/mutation_check.py`, week6 copied): 74 of 75 killed in
`stratified_tests.py` (the survivor sizes a buffer one longer, with a trailing zero that cannot change a tail sum); 21
of 26 in the script (survivors: help text, `required=`, `mkdir(parents=)`, JSON indent, and leave-one-out of a single
stratum, which is empty either way).

### S0, part 2: variance decomposition in Keller et al.'s terms (no new episodes, 2026-12-10)

*Reported, no rule.* Keller et al. (arXiv 2610.29730, Sec. 3.3 and 4.4) split the variance of single-execution success of
SmolVLA on LIBERO-10 into task, reproducible within-task (initial state) and execution parts, "corrected for the
sampling variance of three-execution means", and found the within-task share small (3-7% at round 0, 20-25% at round
10, for their low-data primaries). They give no estimator, so `variance_decomposition.py` uses the standard balanced
nested method of moments (runs in states in tasks; negative estimates truncated at 0 for the shares), with 95%
bootstrap intervals over tasks and then states (each state keeps its runs). `stage2_s0_variance.py` applies it to the
committed base-policy episodes (`n_action_steps` 10, init states 0-9; sources' sha256 in the output):
`week6/stage2_s0/variance.txt` (+ `.json`).

| Design | Episodes | Task | State within task | Execution |
|---|---|---|---|---|
| 5 weak tasks x 10 states x 16 runs (steps 0 + 1) | 800 | 2.5% (0.0-22.8) | 45.0% (25.3-57.6) | 52.5% (36.1-69.0) |
| the same without task 8 | 640 | 4.5% (0.0-28.3) | 47.0% (25.1-61.9) | 48.4% (31.1-67.3) |
| 5 weak tasks at Keller's k = 3 (seeds 0-2) | 150 | 4.1% (0.0-30.3) | 51.5% (21.9-68.6) | 44.4% (23.0-67.2) |
| all 10 tasks at k = 3 (step 0) | 300 | 29.0% (10.1-54.0) | 32.7% (11.0-45.8) | 38.4% (21.2-64.7) |
| tasks 4, 6, 7, 8 x 32 runs (steps 0 + 1 + 6) | 1,280 | 0.0% (0.0-13.0) | 41.8% (24.7-50.5) | 58.2% (47.6-71.5) |

For this released checkpoint the reproducible state share is about a third to a half of the variance in every design,
larger than Keller's 3-7% and 20-25%, and its interval excludes their round-0 value in all five designs. Checks: the
800-episode design has step 1's 377/800 successes, and the three raw parts sum to the Bernoulli variance within
0.01 (a test). *Limits:* our estimator, not theirs; init states 0-9 only (Keller: all 50); the five weak tasks were
chosen for low success, so their task share is small by construction (the 10-task row is the closer comparison);
task 8's stove is not fixed by its init state, which moves variance from state to execution; with 4-10 tasks the task
share's interval is wide. This puts the paper's per-state labels and Keller's "small within-task share" side by side in
the same terms instead of setting correlations against their shares.

### S0, part 3: register of the pre-registered protocols (no new episodes, 2026-12-10)

For the Stage 2 supplement's "timestamped hashes of each pre-registered rule". `stage2_s0_register.py` reads every
provenance record of each step's run folder (Kaggle or Colab; local smoke folders are not runs), takes the README as
it stood at the earliest commit those episodes ran at, cuts the step's section and records its sha256, the commit's
time and the first episode's time (both in UTC), and whether any tree was dirty: `week6/stage2_s0/register.txt`
(+ `.json`). All 23 run folders (steps 0-20, 3b, 5a, 5b) pass: each step's section is in the commit its episodes ran
at, that commit predates the first episode, and no provenance record has a dirty tree. It shows the protocol text
was committed with the code that produced the data, not that no wording changed between design and run (the README's
"changed after" notes say where it did). Flags, informational: steps 2 and 3b name no rule with the words the script
looks for; step 5b shares "Step 5" with 5a, whose result was already in that section when 5b ran.

## Step 20: must the arm offset persist? (Stage 2 S1, design 2026-12-03)

*Fixed 2026-12-03, before any step-20 episode (the user chose Kaggle and left the drifting arm to me: it stays,
reported only and run last). Final once the code passes its review and is committed.*

Step 19 showed that a constant arm offset, found by search, reaches step 18's eight states as often as a constant noise
(55/800 against 50/800). Step 18 showed that for the noise, persistence matters: the noise redrawn at every inference
solved 1 of 160 on these states, a noise drifting with correlation 0.5 per inference 9 of 160 (as constant noise on
the same ids). Step 20 asks the same of the offset. If a redrawn offset also fails, the paper's claim becomes
"a perturbation that stays correlated over the episode, found by search", whatever its channel; if a redrawn offset
works, the claim is weaker still (any added action variation does).

**Hypothesis.** Written before any step-20 episode. An arm offset redrawn at every inference, of the same per-dimension
size, succeeds less often than a constant offset on these states (expected near sampling's rate, about 0.6%, against
about 6-7%), as the redrawn noise did in step 18.

**Conditions** (base policy, ordinary sampled noise, offset added to every executed action as in step 19, scale 1 =
`action_offset.ACTION_STD`; offset j holds for the 10 actions of inference j):

| Condition | Offset at inference j | Ids per state |
|---|---|---|
| `sampled_offset1` | o_j = o_0 (constant; concurrent replicate of step 19) | 50 |
| `sampled_offset1_rho0` | o_0, then o_j drawn afresh (independent) | 50 |
| `sampled_offset1_rho0.5` | o_j = 0.5 o_{j-1} + sqrt(1 - 0.25) s xi_j (reported only) | 50 |

o_0 is the id's step-19 offset (`action_offset.make_offset(id, 1)`), so all three conditions start from the same
offset; s = ACTION_STD and xi_j ~ N(0, I_7) from the id's own innovation stream (seed 70,000,000 + id), so every o_j has
the same distribution as o_0 and corr(o_j, o_{j-1}) = rho, as `noise_processes.ar_repeat` does for the noise.
Implementation: `action_offset.OffsetProcess` advances when the policy runs an inference (a wrapper on the model's
`sample_actions`, as the noise processes use), not by counting steps; `deep_noise_search.py --offset_rho r`.

**States, ids.** Step 18's eight states; state i (step 18's order) has ids 34000 + 200i + j, j = 0-49, used by no
earlier step (step 19 used 30000 + 200i + j, j < 100); episode seed 1000 + id. The same ids in all three conditions.

- *Harness, first, stops the run* (as step 19): per state the two committed `repeat` episodes, rerun through the new
  code path at offset 0; both must reproduce success and steps; fewer than 7 of 8 states stops the run.
- *Episodes.* 50 ids x 8 states x 3 conditions = 1,200, in blocks of 10 ids, the two tested conditions' blocks first,
  so `sampled_offset1_rho0.5` is the one lost if the session runs short. The rule is read only when every episode of
  the two tested conditions is in.

**Rule** (pooled over kept states; the test is stratified by state, following S0).

- *Gate:* `sampled_offset1` has at least 10 successes (expected about 25-28 at step 19's rate); otherwise not read.
- *Test:* `sampled_offset1` above `sampled_offset1_rho0`, exact stratified one-sided test
  (`stratified_tests.exact_stratified_greater`), at 0.05.

**Reading, fixed when the protocol is fixed.**

- *Harness stopped the run or gate fails:* not read.
- *Test passes:* **the offset must persist.** Persistence matters for the arm offset as for the noise; the claim is about
  perturbations that stay correlated over the episode.
- *Test fails:* **not shown that the offset must persist**, with the rate-ratio interval (`analyze_step18.ratio_interval`);
  if its lower end is above 0.5, a redrawn offset keeps half the constant offset's rate and the claim weakens to
  "added action variation found by search". This branch has the same low power as the drifting arm's: at equal rates
  the lower end clears 0.5 with probability only 0.52-0.68, so a redrawn offset that works as well as a constant one
  is read "not shown" without the "keeps half" clause about a third to a half of the time.

*Reported, not part of the rule:* `sampled_offset1_rho0.5` against `sampled_offset1` (ratio interval, stratified p);
`sampled_offset1` against step 19's 55/800 (same code, other ids: does step 19 replicate?); per-state counts; exact
intervals; the pooled Fisher p beside the stratified one.

**Power (`calibration/step20_power.py`, exact over both arms' binomials, pooled, so slightly optimistic; an
estimate).** 400 episodes per arm, test at 0.05. Constant offset at 6.9% (step 19): a redrawn offset at a quarter of
that is shown below with probability 0.98, at a tenth 1.00, at half 0.67; at equal rates it is wrongly "below" with
0.04. At 5.0%: 0.91, 0.99, 0.52 and 0.04. The gate passes with probability 0.996 or more. `sampled_offset1_rho0.5` at
400 would show "keeps half" with probability only 0.52-0.68 even at equal rates, so it is reported, not tested; 600
per arm would raise that to 0.72-0.86 at +2.4 h.

**What it cannot show.** As step 19: one offset form, in effect on the arm only, eight states chosen because constant
noise works there. A redrawn offset with the same per-step size also has a smaller episode-mean (it averages out),
which is the point of the comparison, not a confound to remove.

**Compute (estimate).** 1,200 + 16 harness episodes; most fail and run 520 steps, so at about 170 per hour on Kaggle
2 x T4 about 7.1 h plus about 0.8 h of install and checks: one session. On Colab T4 (62-69 per hour) all three arms
would need about 18-20 h, about 21-23 compute units, and Colab episodes are self-contained (step 19's reference is not
used by the rule).

**Code.** `action_offset.OffsetProcess`, `install_offset_process`, `with_offset_process` and
`deep_noise_search.py --offset_rho` (`tests/test_action_offset.py`); `analyze_step20.py`
(`tests/test_analyze_step20.py`); `build_step20_notebook.py` (`tests/test_build_step20_notebook.py`), which writes
`kaggle_step20_offset_persistence.ipynb` pinned to a clean commit; `calibration/step20_power.py`;
`check_step20_offsets.py`.

**Checks before the run (2026-12-03).**

- Tests: the full suite passes (1,145), and the invariant checker passes.
- Mutation checks (`tools/mutation_check.py`, week6 copied):
  - new `action_offset.py` code: 9 of 9 mutants killed, plus 15 of 16 in `OffsetProcess`. The survivor turns the
    rho = 1 shortcut off; the AR formula then gives the same offset exactly, so it is equivalent.
  - `analyze_step20.py`: the survivors are boundary equalities (p exactly 0.05, ratio exactly 0.5), rounding
    digits, a range bound already enforced by the folder names, and report formatting. Tests were added for rows of
    another state, the step-19 replication p, the report's percentages and its dropped-state line.
- Switched-off check on the real model (`check_step20_offsets.py`, local RTX 4090, task 0 state 8, id 34000, 40
  steps; `week6/noise_reachability_step20/smoke/check_step20_offsets.json`):
  - rho = 1 through the inference hook gives step 19's constant-offset actions bit for bit (max difference 0.0),
    with one advance per inference (4 in 40 steps);
  - rho = 0 starts from o_0, holds it for each inference's 10 actions, and changes it at every later inference
    (largest change 0.07-0.14).
- Fresh-context review (research-code-reviewer, 2026-12-03): nothing blocking; it confirmed one advance per
  inference on lerobot's path, rho = 1 bit-identical, the AR statistics over 4,000 ids, the stratified test, the
  provenance refusals and the notebook order. Fixed after it:
  - a drifting block cut short by the deadline no longer stops the report (the rule is read; drifting is "not
    complete"), with a test;
  - the notebook runs `check_step20_offsets.py` on the Kaggle machine every session, before the harness, because the
    harness (step 19's zero-offset path) does not pass through the offset process;
  - each job's GPU follows its block and state, not its condition;
  - the S0 output records its commit, and the offset check its full provenance;
  - two README sentences: the power of "keeps half" above, and the S0 reading.
- Smoke run through `deep_noise_search.py`: one full episode per condition (id 34000, task 0 state 8, local GPU)
  wrote the expected result files, and the provenance carries `offset_rho`. Local episodes are not results: outcomes
  are GPU-specific.

**Result (Kaggle, 2026-12-03/04, one session; `week6/noise_reachability_step20_kaggle/`).** Reading: **not shown that
the offset must persist**. The harness reproduced on 8 of 8 states, the offset check passed on the Kaggle machine, and
all 1,200 episodes are in. Pooled over the 8 states: `sampled_offset1` 25/400 (6.2%; gate passes), `sampled_offset1_rho0`
19/400 (4.8%; exact stratified one-sided p 0.219, fails; rate ratio redrawn/constant 0.40-1.44, lower end below 0.5, so
no "keeps half" clause). The hypothesis (a redrawn offset near sampling's rate, about 0.6%) is not supported. Reported:
`sampled_offset1_rho0.5` 33/400 (8.2%; ratio to constant 0.76-2.32); the constant arm replicates step 19 (55/800, other
ids; two-sided Fisher p 0.783). Unlike the noise in step 18, redrawing the arm offset does not bring success down to
sampling's level; the run cannot tell "keeps most of the rate" from "loses some of it".

## Stage 2 S2: which explorer finds successes on unseen resistant states, at equal budget? (E1, 2026-12-10)

*The user chose on 2026-12-10, before any S2 episode: held-out states 30-49, 40 episodes per state per arm, and the
data-based hypothesis below. Fixed at `8b4e72a`, before the run.*

**Result (Kaggle, 2026-12-10, one session; `week6/noise_reachability_stage2_s2_kaggle/`). T1 passes**: on the five
selected states, all of task 0, `repeat` 13/200 against `sampled` 0/200 (exact stratified one-sided p 9.25e-05;
coverage 4 of 5 states against 0). Interval readings: ticket 22/200, ratio to `repeat` 0.82-3.66 (descriptive,
clustered; H-b's "not twice" not confirmed); offset 5/200, ratio 0.11-1.15 ("keeps half" not shown, so H-c is not
supported). Only task 0 had held-out states at 0 of 32, so the result does not speak for tasks 4, 6 and 7. Harness 12
of 12; an independent check agrees on every count and on p.

The paper's explorer claim is that a perturbation held for the episode, found by search, solves states that ordinary
sampling almost never solves (steps 8, 11, 18, 19). A referee will ask two things the earlier steps did not measure at
equal cost on states nobody has searched (unsearched, not unseen: step 13 ran base `sampled` episodes, seeds
200-207, on states 30-49 of tasks 0, 6 and 7; S2 does not use them for anything): does a per-task "golden ticket" (arXiv 2603.15757) do as well without any
per-state search, and does sampling catch up with the same number of episodes? S2 answers with yield (successes per
episode) and coverage (states with at least one success) per explorer, each given the same episodes on the same states.
Coverage is what a self-improvement method needs: a state with no success gives it nothing to learn from.

**Design input, no new episodes (`calibration/stage2_s2_ticket_rate.py`, `week6/stage2_s2/ticket_rate_on_resistant_states.txt`;
exploratory).** On the 16 states of 0-29 that resisted sampling before step 16 (step 1's 0 of 16, step 8's 0 of 32),
step 16's 50 constant noises per state succeed 44/800 (5.5%) in random order. Taken in per-task ticket order (ranked on
the task's other map states, the state left out), the first 10, 16 and 25 ids succeed 7.5%, 7.4% and 6.5%. So the
ticket's order helps little on these states, and the plan's E1 hypothesis ("constant noise yields at least twice the
ticket") is not expected to hold. These states are of tasks 0, 4 and 6 only (task 7's resistant states, 33, 38 and
47, are above 29), so the expected rates leave task 7 out.

**Hypothesis.** Written before any S2 episode. On held-out states that resist sampling, at equal episodes:
(H-a) constant noise found by search yields more successes than sampling (expected about 5.5% against under 1%);
(H-b) a per-task ticket order yields about as many as blind constant-noise search (expected ratio 1.0-1.4, not 2 or
more); (H-c) a constant arm offset yields about as many as constant noise (steps 19 and 20).

**States.** Step 16 reserved states 30-49 of tasks 0, 4, 6, 7 (without 7/33, 7/38, 7/47) "for
testing a method later". The ticket is such a method (chosen on 0-29), so S2 would use them, as no other unsearched
states of these tasks exist; the cost is that a later transfer test (S6) shares them. *Screen* as step 8: the 77 states
in rounds over tasks 0, 4, 6, 7 with the lowest state first, `sampled` ids 50000 + 40i + j (i = the state's place in
that order, j = 0-7), then j = 8-31 on the first 30 states at 0 of 8 in screen order (a cap on cost; about 18 are
expected, so it should not bind); *eligible* = 0 of 32. Up to S eligible states are taken in the
same rounds, each after `check_scene.py`. The screen's episodes do not count in any arm (they selected the states).
Expected about 10 eligible states (16 of 120 among 0-29, an estimate).

**Arms**, B episodes per eligible state each, on Kaggle T4 (fixed noises are deterministic per GPU type), episode
seed 1000 + id:

| Arm | What runs | Ids on the e-th eligible state |
|---|---|---|
| `sampled` | base policy, ordinary sampled noise | 56000 + 100e + j, j < B |
| `repeat` | a fresh constant noise per episode (blind search) | the same ids |
| `ticket` | constant noise, the task's step-16 ids in ticket order: ranked by success over the task's 30 map states, ties by id | first B of 10000-10049 |
| `offset` | base with a constant arm offset, scale 1 (step 19's `sampled_offset1`) | the same ids as `sampled` |

**Budget:** up to S = 10 eligible states, B = 40 episodes per state per arm (1,600 arm episodes). B is at most 50 (the
ticket has 50 ranked ids).

**Harness, first, stops the run:** step 16's 12 committed 7/38 episodes, at least 11 of 12 equal (success and steps).

**Rule.** Stratified by state (`stratified_tests`), reported with Mantel-Haenszel odds ratios and pooled rate
ratios (`analyze_step18.ratio_interval`).
- *Gate:* at least 4 selected states (eligible and through the scene check); otherwise not read.
- *T1 (H-a):* `repeat` above `sampled`, exact stratified one-sided, at 0.05, read whatever `repeat`'s count (few
  `repeat` successes are evidence against H-a, not a reason to withhold the test).
- *H-b, H-c: interval readings, not tests* (power below), made only if `repeat` has at least 5 successes: the
  ticket/`repeat` and offset/`repeat` rate ratios with 95% intervals; "ticket at least twice" is excluded if the upper
  end is below 2, "offset keeps half" if the lower end is above 0.5. The ticket's interval is descriptive only: it
  runs the same ids on every selected state of a task, and step 16's T1 showed a noise's success is shared within a
  task, so its episodes are clustered and the interval (which treats them as independent) is too narrow.
- *Reported:* per state and arm, successes and first-success index; coverage per arm (states with at least one
  success); yield per 1,000 episodes with exact intervals.

**Power (`calibration/stage2_s2_power.py`, `week6/stage2_s2/power.txt`; pooled exact binomials, an estimate).**
`repeat` at 5.5%. T1 at 0.025 (stricter than the rule's 0.05, so conservative) against sampling at 0.4% (steps 8 and
11) or a pessimistic 1%: 10 x 25: 0.94 /
0.78; 12 x 25: 0.98 / 0.87; 10 x 40: 1.00 / 0.96. The interval readings are weak: with the ticket equal to `repeat`,
the upper end falls below 2 with probability 0.37 (10 x 25) or 0.56 (10 x 40); a ticket truly twice as good is shown
above `repeat` with 0.52 or 0.76; an offset equal to `repeat` "keeps half" with 0.37 or 0.56. S2 therefore measures
H-a well and can only bound H-b and H-c.

**What it cannot show.** One checkpoint and four tasks; eligible states are those the screen yields, not a random
sample of hard states; the ticket is the step-16 ranking, not the paper's procedure (which picks one noise per task),
because one fixed noise on one state is a single deterministic draw; budgets of 25-40 per state say nothing about
sampling at thousands of episodes.

**Compute (estimate, about 170 episodes per hour on Kaggle 2 x T4).** Screen 616 + about 430 episodes (step 8 sent 14
of 60 states to its second part; about 6 h); arms 1,600 (about 9.5 h); about 17 h with checks: two sessions, the screen
in the first.

**Code.** `analyze_stage2_s2.py` (screen order and ids, selection, the ticket order from step 16's committed table
(sha256-checked), the arms' ids, flags and blocks, the per-session harness, the rule and the report;
`tests/test_analyze_stage2_s2.py`), `build_stage2_s2_notebook.py` (`tests/test_build_stage2_s2_notebook.py`), which
writes `kaggle_stage2_s2_explorer_yield.ipynb` pinned to a clean commit; `calibration/stage2_s2_ticket_rate.py`,
`calibration/stage2_s2_power.py`. Episodes run through the existing `deep_noise_search.py` and `check_scene.py`
unchanged. Ids: screen 50000 + 40i + j (i = place in the screen order, j < 32), arms 56000 + 100e + j (e = place in the
selection, j < 40), the ticket's step-16 ids 10000-10049; one fixed noise is one deterministic episode, so each block
runs its ids sorted and the ticket's order enters only the reported first-success index.

**Checks before the run (2026-12-10).**
- Tests: the new tests and the full suite pass; the invariant checker passes.
- Fresh-context review (research-code-reviewer, 2026-12-10): nothing wrong in T1's number. Fixed: the arms stage
  sent all four arms of a block to one GPU (now alternating job by job, as steps 18-19); a `repeat` count under 5
  withheld T1 (now T1 is always read and only the interval readings wait for 5); the ticket interval's clustering
  (stated, descriptive only); the screen's cap of 30 (now stated); provenance checked at the screen and selection
  gates; a guard on the scene-check loop; the report prints the rate intervals and the MH odds ratio; README wording
  (selected, not eligible, states; the power level; step 13's episodes on these states; task 7 absent from the design
  inputs).
- Mutation check (`tools/mutation_check.py`) of `analyze_stage2_s2.py`: 162 of 167 killed (after the review's fixes) once tests were added for
  the survivors; the five left are equivalent (a uniform shift of every id's win count, rounding digits of the offset
  std, p exactly 0.05, and a default argument whose fallback gives the same ticket).
- Smoke run through the real entry points (local RTX 4090, one 40-step episode per command form and one scene check;
  `week6/stage2_s2/smoke/`): all exit 0, the result files are the ones the analysis reads, and the real provenance
  records pass the settings check (the screen's once its protocol ids are used).
- A cross-check: the ticket order's best ids per task are step 16's reported best tickets (10009, 10004, 10036, 10017).

## Stage 2 S3: do constant-noise successes survive a perturbed scene? (DRAFT 2026-12-11)

*The user chose on 2026-12-11, before any S3 episode: all 79 hits, levels f = 0.1, 0.3 and 1.0 with K = 4, and objects
and arm perturbed together. After the code review the same day, also before any S3 episode, the user chose the matched
control with each (task, id) tested once ("Hits tested", "Arms"), in place of a fresh control for every hit. Code
committed with the review's fixes (6267947). A second fresh-context review (2026-12-11, still before any S3 episode)
led to four changes the user chose: zero-rate controls distinct within a task and never a hit ("Arms"), a pre-registered
reading on the step-16-id pairs alone ("Rule"), a scene that moved only partly counts as invalid instead of stopping the
check ("Perturbation"), and softer wording of what the match removes.*

Every success found so far (steps 5a-20, S2) is one fixed noise on one exact benchmark scene, and a fixed-noise
episode is deterministic, so "replays" are not evidence of robustness. Two earlier results bracket the question
without answering it: perturbing the *noise* of a hit (std 0.3, steps 5a, 7, 8) kept 22 of 60 successes in step 8;
moving to *another init state* of the task transfers weakly (step 9 not shown; step 16's T1 shows a noise's success
is shared within a task). S3 perturbs the *scene* around the state a hit was found on. A referee's question: is a
constant-noise success a knife-edge of the exact scene (then a method can only replay it), or a region a small
change of the scene keeps (then it is learnable and usable in the real world)? It is also the plan report's item 6
("perturbed scenes ... the honest test of a resettable-search recipe").

**Hypothesis (data-based; written before any S3 episode).** At a perturbation of 0.3 of the benchmark's own spread
(about 4 mm per object, 0.006 rad per arm joint), the hit noises keep about a third of their successes, as the noise
jitter of the same relative size did (step 8: 22/60), clearly above their matched controls on the same scenes (noises
as good on the task's other states that failed on the exact one; expected near the task-level rate, about 4-6%). At 1.0
of the spread hits fall towards their controls. *Restated after the review (2026-12-11, before any episode): the first
draft compared with a fresh control of about 6%.*

**Perturbation.** `calibration/stage2_s3_init_spread.py` (`week6/stage2_s3/init_spread.txt`): across a task's 50
benchmark init states only the 7 arm joints (std about 0.02 rad) and each object's x and y (std about 1.4 cm; the
smallest objects 0.6 cm) vary. A perturbed scene adds to those dimensions Gaussian noise of f times that task's
per-dimension std, from a seeded generator; nothing else changes (heights, orientations, velocities). It is applied by
replacing the state in `LiberoEnv`'s init-state array from project code (no change to LeRobot or LIBERO), then the usual
reset and 10 settling steps. A *scene check* (`check_perturbed_scene.py`, no policy) refuses a scene that is not a
plausible layout: after the reset it runs 20 more no-op steps (in the check only) and compares each object's shift (rest
minus start position) with its shift from the unperturbed state; a difference above 1 cm (an object pushed out of an
overlap, or fallen) makes the scene invalid. The benchmark's own objects shift: in task 0 objects lying on their side
are still in the air after the 10 settling steps and land about 5 steps later, so the shift is compared, not measured
from zero. Each state and scale has a pool of 12 seeds (0.1: 100-111, 0.3: 300-311, 1.0: 1000-1011), all checked; the
run uses the first 4 valid ones, and a state with fewer uses those it has (reported). The hit and its control run on the
same scenes, so this cannot favour either. The check also confirms that the perturbation reached the simulator: right
after each reset, the objects' x/y are compared with their x/y right after the benchmark reset (a perturbation that never
arrived leaves them equal: the simulator is deterministic). If they moved by 1e-9 m or less the check stops with an
error, and the analysis refuses a scene row without a recorded move (review 2026-12-11: a perturbation that never
arrived would have passed as a valid scene at small scales). A scene that moved by less than half the injected offset's
size (an object pushed back while settling) is *invalid*, as one that fails the shift test (second review: stopping on
it would end a whole run). The check reads object positions only: it does not see a change of
orientation, and an object whose x/y does not vary across the benchmark states is neither perturbed nor checked.

**Hits tested.** All 79 known hits on resistant states, fixed by rule: step 16's 44 on the 12
resistant states of 0-29 (tasks 0, 4, 6) and S2's 35 on its 5 held-out task-0 states. The same noise is a hit on
several states of a task 14 times (41 hits), and those states' results would then not be independent, so each
(task, id) is tested once, on its first state in (task, state) order: 52 hits on 16 states (38 task 0, 10 task 4,
4 task 6).

**Arms: matched controls.** The review (2026-12-11) found that the hit noises are good for their whole task: the 66
step-16-id hits succeed on 11.6% of their task's other resistant states (49 of 424), against 5.5% for any id (44 of
800), so a fresh control would let T1 pass even if every success were a point. Each tested hit (t, s, k) therefore gets
a *matched control*: a noise of the same pool, tried on the same exact state, that failed there. For step 16's ids, the
failed id on (t, s) (step 16's map; S2's ticket arm for states 30-49) whose success rate on the task's other resistant
map states is nearest k's (ties: lower id); every match is exact. For S2's fresh `repeat` ids, the failed `repeat` id on
(t, s) nearest k. For step 16's ids, among equally near rates a control not yet used on another state of the task comes first, then one
that is never a hit in the task; for S2's `repeat` ids an unused id comes first and id distance second (second review: a
control shared by several states would correlate them, as a repeated hit does).
The resulting design (`analyze_stage2_s3.design()`, from the two sha256-checked tables) has no control shared between
states; 10 of the 52 controls are a hit on another state of their task (none is a hit on its own state; for each
of the 10, every equally rate-matched failed id on that state is also a hit elsewhere in the task, as high-rate ids
tend to be). Once (task, id) duplicates are dropped, the 39 tested step-16-id
hits average 4.2% on the task's other states (`week6/stage2_s3/power.txt`), so most of that task-level advantage came
from the repeated ids. The match makes hit and control equal on that one measured quantity; it does not make them
equal in everything else (both noises were chosen by how they did on the exact scene, and the 13 S2 `repeat` pairs are
matched by id distance only, with no rate to match). Both arms of a pair are replayed
once unperturbed (f = 0) on the run's hardware; a pair is *valid* if the hit succeeds and the control fails again, and
only valid pairs run perturbed. A state's K = 4 scenes of a level are shared by all its pairs. Levels f = 0.1, 0.3 and
1.0; 0.3 runs first.

**Rule.**
- *Gate:* at least 26 of the 52 pairs valid at f = 0, else not read.
- *T1:* at f = 0.3, hit above its matched control: per state d = hit successes - control successes over its valid pairs
  and scenes; exact one-sided sign-flip test over states (the state is the unit: pairs on one state and their scenes
  are correlated), at 0.05.
- *Reading, not a test (pre-registered, second review):* the same statistic at f = 0.3 on the 39 step-16-id pairs
  (14 states) alone, whose controls are rate-matched exactly; it shows whether T1 leans on the 13 unmatched S2 pairs.
- *Readings, not tests:* per level, the hit and control rates with episode-level exact intervals (they ignore the
  clustering by state, pair and scene, so they are narrower than the uncertainty) and the same sign-flip p at f = 0.1
  and 1.0.
- *Reading of T1:* passes, "a constant-noise success survives a small change of the scene better than an equally good
  noise that failed there: it is a region, not a point"; fails, "not shown that a success survives a scene perturbation
  of 0.3 of the benchmark's spread better than a matched noise".

T1 needs only the f = 0.3 level complete; a level not finished is reported as unfinished and not read, and
episodes of an unexpected scene stop the analysis.

**Episode seeds.** Unperturbed replays use S2's episode seed 1000 + id; perturbed episodes use the perturbation seed as
the episode seed (the same for hit and control); the scene check resets with seed 0. On tasks 0, 4 and 6 the
environment seed moves no body (FAIL-010), and the noise is fixed by its id, so this changes nothing in the scene.

**Caveats.** The pairs are selected by the replay (hit succeeds, control fails again), which favours the hit at f = 0
by construction; that is why f = 0 is a gate and not a level of T1. The power estimate below assumes independent
states and a control rate constant across states.

**Power** (`calibration/stage2_s3_power.py`, `week6/stage2_s3/power.txt`; simulation, an estimate): with the 16
states as the unit, all 52 pairs valid, hit rates varying between states (Beta, concentration 4) and the control at the
tested hits' 4.2%: at K = 4, hit rate 0.20 gives power 0.857, 0.25 gives 0.953, 0.30 gives 0.993; with hits no better
than their controls T1 passed in 0.3% of runs (the test is conservative here). So T1 can detect the hypothesised third
and a retention down to about a fifth, not less.

**Compute (estimate; S2 ran about 200 episodes per hour on 2 x T4).** 104 replays + 52 x 3 x 4 x 2 = 1,352 episodes
at most (fewer if pairs are invalid), about 7 h, one long session or two.

**Code.** `vla_core/envs.py`: `init_state_spread`, `perturbed_init_state` (seeded by task, state and seed),
`override_init_state`/`restore_init_states` (`tests/test_perturbed_init_state.py`). `deep_noise_search.py`:
`--perturb_scale`/`--perturb_seeds`, off by default, so every earlier command is unchanged; each id crosses the seeds
and writes `perturb_repeat_f<f>_n<id>_state<s>.csv` (`tests/test_deep_noise_search_perturb.py`).
`check_perturbed_scene.py` (`tests/test_check_perturbed_scene.py`). `analyze_stage2_s3.py`: hits from the two committed
tables (sha256-checked), the tested pairs and their matched controls, replay and scene gates, settings checks, exact
sign-flip test, report (`tests/test_analyze_stage2_s3.py`). `build_stage2_s3_notebook.py` writes
`kaggle_stage2_s3_perturbed_scenes.ipynb` (`tests/test_build_stage2_s3_notebook.py`). Run order: harness (every
session), replay of the 52 pairs (gate), scene checks of the states with a valid pair (gate), then the perturbed
episodes by level, 0.3 first.

**Smoke run (local RTX 4090, 2026-12-11, `week6/stage2_s3/smoke/`).** Full-length episodes through the real entry
points: S2's hit 56001 on 0/33 replays unperturbed (258 steps; 248 on Kaggle's T4) and its matched control 56000 fails;
on scene 300 of scale 0.3 the hit succeeds (308 steps) and the control fails. The scene check of 0/33 ran all 37
resets: every perturbation arrived; scale 1.0 seeds 1004 and 1007 invalid. Its first run stopped at seed 1004, where an
object pushed out of an overlap during settling failed the arrival test as first written (move equal to the injected
offset); the test now stops only on a scene that did not move, a partial move makes the scene invalid, and the
validity check refuses that scene. In this run every scene moved at least 0.992 of the injected offset. The records pass
`analyze_stage2_s3.check_settings` once the smoke's shortcuts (one pair, one seed) are replaced by the protocol's
values; the trees were dirty (uncommitted code).

**Result (Kaggle v1, `swagatk/stage2-s3-perturbed-scenes`, one session, 2026-12-12; `week6/noise_reachability_stage2_s3_kaggle/`).**
Harness 12/12; all 52 pairs valid at f = 0. **T1 fails** (p 0.0723): at f = 0.3 hits 53/186 (28.5%), matched
controls 26/186 (14.0%), over the 14 states with valid scenes; the difference rests mostly on 0/33 (20/32 vs 3/32).
Reading: *not shown that a success survives a scene perturbation of 0.3 of the benchmark's spread better than a
matched noise.* Readings, not tests: f = 0.1 hits 60/186 vs controls 20/186 (p 0.00049), f = 1.0 53/185 vs 39/185
(p 0.108); the step-16-id pairs alone at 0.3 34/134 vs 20/134 (p 0.082). Hits keep about 30% of their successes at
every scale, as hypothesised, but the controls rise to 11-21% on perturbed scenes, not the 4.2% the power estimate
assumed, so the test had less power than estimated. Three states lost scenes (0/2 all, 0/5 and 6/20 some) because an
object already moves in their benchmark state (on 0/2 it falls off the table), so any perturbation changes where it
lands by more than 1 cm. The notebook's last analysis step stopped on those states' missing files (no episode is run
without a valid scene); fixed in 32280c3 and the report written locally; an independent recount
(`checks/check_s3_v1.py`) agrees on every number.

## Stage 2 S4: do constant-offset successes distil into the weights as constant-noise successes do? (protocol 2026-12-12, before any S4 episode)

*The user chose on 2026-12-12, before any S4 episode: test 1 "O above base", then test 2 "O against N"; one
multi-task adapter per arm and training seed.*

Step 19 found that a constant *action offset*, found by search, reaches step 18's resistant states about as often as a
constant noise (offset scale 1 55/800 against noise 50/800), so the paper's claim narrowed to "a persistent perturbation
found by search". Step 10 showed that constant-noise successes, trained into a LoRA with step 4's update, make resistant
states solvable with ordinary sampled noise (N 77, 71, 83 of 192 against base 1). S4 asks whether that second result is
specific to noise: do offset successes, whose recorded actions include the offset, distil as well?

**Hypothesis (data-based; written before any S4 episode).** Offset successes distil: on the 8 trained states, a LoRA
trained on them (O) succeeds with sampled noise and no offset in clearly more episodes than the base (base 3 of 1,220
committed sampled episodes there), in at least 2 of 3 training seeds. Expected: O near N, both of the order of step 10's
40% (`week6/stage2_s4/power.txt`); no prediction of a difference between O and N.

**States and data** (`analyze_stage2_s4.candidates()`, `calibration/stage2_s4_candidates.py`,
`week6/stage2_s4/candidates.txt`). Step 18's 8 resistant states 0/6, 0/8, 4/11, 4/26, 6/8, 6/12, 7/33, 7/47, where
both kinds of success exist. *O:* every committed success of a constant offset (scale 1 or 2, `sampled` noise, no
`--offset_rho`) there: 115 (steps 19 and 20). *N:* every committed T4 success of a constant noise (`repeat`, no jitter,
no adapter) there: 138 (steps 7, 8, 9, 10, 16 and 18); step 5a's 15 on 0/6 and 0/8 are left out because they were found
on an A100. All on Kaggle T4s, `lerobot/smolvla_libero` at `a24f1f3804`,
`n_action_steps=10`, episode seed 1000 + id. Each is replayed once with recording on the run's hardware; a failed replay
is not trained on. *Matching* (`analyze_stage2_s4.match()`): per state, both arms keep n = min(O, N) successful replays,
drawn by a shuffle seeded with (state, arm), so the number of episodes and the state mix are the same in both arms: 108 per arm
if every replay succeeds (22, 14, 8, 7, 16, 12, 19, 10 per state). By the committed step counts that is 16,736 training
frames for O and 16,128 for N. Six O ids are in the match at both scale 1 and scale 2 (same sampled noise, same offset
direction), so O has 102 distinct ids against N's 108.

**Training.** `self_filtered_bc.py --stage train` with step 10's settings (LoRA r16/alpha32 on the action expert's seven
projections, 2,000 steps, batch 16, lr 1e-4, `--selection success`, no validation states), one adapter per arm and
training seed 0-2 over all four tasks' episodes (each episode carries its own instruction): O0-O2, N0-N2. The recorded
action of an O episode is the one sent to the environment, offset included; the evaluation adds no offset. With about
16,000 frames, 2,000 steps of 16 sample each frame about twice, against about 5.8 times for step 10's task-0 adapters
(5,473 frames): the recipe is diluted, with unknown effect, so N is also the positive control.

**Evaluation.** Sampled noise, hard resets, no offset (`self_filtered_bc.py --stage eval`): base, O0-O2 and N0-N2, each on
the 8 states x episode seeds 16-47 (256 per policy, 1,792 in all). Harness every session: step 16's 12 committed 7/38
episodes, at least 11 reproduced, as S3.

**Rule.**
- *Gate:* at least 40 matched episodes per arm after replay, else not read.
- *Test 1, O learned:* per training seed i, O_i against base on the 256 paired episodes, exact one-sided McNemar at
  0.05; passes if it passes for at least 2 of the 3 seeds.
- *Test 2, only if test 1 passes, O against N:* O_i paired with N_i by episode, pooled over i (768 pairs), exact
  two-sided McNemar at 0.05, and O_i - N_i has the same sign in all 3 seed pairs (a tie does not count; added by the
  user on 2026-12-12 after the code review, before any S4 episode). Its p treats the 768 pairs as independent, which they are not (see Power), so a pass is
  read only as a difference between these six adapters, not between the two kinds of data.
- *Positive control:* N_i against base, by test 1's rule.
- *Reported, not tested:* each policy's successes with exact intervals and per state; O_i against N_i per seed (two-sided);
  the O - N difference with a paired interval (too narrow for the same reason as test 2's p).
- *Reading.* Test 1 and the positive control fail: "neither arm shown to distil", nothing is said about offsets. Test 1
  fails and the control passes: "not shown that offset successes distil, while noise successes do". Test 1 passes and test 2 does not: "offset successes
  distil; not shown to differ from noise successes". Test 2 passes: the direction is stated ("distil better" or "worse
  than noise successes"), "for these six adapters".

**Power** (`calibration/stage2_s4_power.py`, `week6/stage2_s4/power.txt`; simulation with independent episodes and
equal rates across states, an estimate). Test 1: O at 2% passes with probability 0.39, at 5% 0.995, at 10% or more 1.000.
Test 2 with N at step 10's 0.401: O at 0.30 differs with probability 0.98, at 0.20 1.000; at equal rates 0.043. With N
at 0.20: O at 0.30 0.995, equal rates 0.049. State-to-state differences make the real power lower. *Adapters differ
too:* the 256 evaluation episodes recur for each training seed and there are only 3 adapters per arm. With assumed logit
SDs between adapters (not measured for S4), test 2 gives p < 0.05 for two equally good arms in 12% of runs (SD 0.3 per
state), 21% (SD 0.5 per state) or 44% (SD 0.3 for a whole adapter), not 5%. Requiring all 3 seed
pairs to agree lowers these to 9%, 14% and 21%, and the probability of detecting O at 0.30 against N at 0.401 to 0.97
with no such differences and 0.49 to 0.87 with them. The test 2 figures above are for the pooled p alone.

**What it cannot show.** Trained states are evaluated on the same scenes with fresh noise, so a pass can be one scene's
motion memorised (as step 10); there are no held-out states. One checkpoint, one round, one data size per state. No arm trains
on ordinary successes, so a gain of O is not shown to come from the offset itself. O's
episodes mix sampled noise with the offset, N's use one noise; the arms differ in more than "offset against noise".

**Run** (`kaggle_stage2_s4_offset_distillation.ipynb`, built by `build_stage2_s4_notebook.py`; analysis
`analyze_stage2_s4.py`). Wrapper checks, then the harness (`--gate harness`, stops the run on failure), then the 24
recorded replay searches (`analyze_stage2_s4.replay_jobs()`; `deep_noise_search.py --record_dir ...
--record_successes_only 1`, offsets with `--action_offset_scale`), then `--gate replay`, which matches per state and
writes the two training lists to `gate_replay.json`; the notebook copies exactly those recordings to
`train_data/<O|N>/episodes/` (task prefix in the name, since state numbers repeat across tasks). A 20-step timing run
sets the time a training run needs; two adapters train at a time, and an unfinished one restarts from scratch in the
next session. The evaluation runs per policy, task and seed quarter. The analysis refuses: a record with other settings
than the protocol's for its folder, more than one commit, a dirty tree, a non-T4 GPU, a replay or evaluation with
missing or foreign episodes, a harness session, replay, adapter or evaluation part without a provenance record, a training run whose `train_episodes` are not the gate's list, and a `gate_replay.json`
that differs from the one recomputed from the replays.

**Local smoke run** (RTX 4090, `week6/stage2_s4/smoke/`; code check only, no evidence on the hypothesis). `run_smoke.sh`:
recorded replays, 20 training steps on tasks 0 and 7, one evaluation episode per policy and task, and the adapter refused
on task 4. `run_record_check.sh`: nine offset episodes on 7/33 with and without recording give identical success and step
counts, four of them successes (387 to 517 steps).

**Compute (estimate).** Replays: 253 episodes, about 1.3 h at S2's rate of about 200 per hour. Training: 6 adapters at
step 10's 5.17 s per step (`week6/noise_reachability_step10_kaggle/run/train_timing.json`), about 2.9 h each, two at a
time: about 8.6 h. Evaluation: 1,792 episodes, about 9 h. About 19 h, two or three sessions.

**Result (Kaggle v1 and v2, `swagatk/stage2-s4-offset-distillation`, two sessions, 2026-12-12 to 2026-12-14;
`week6/noise_reachability_stage2_s4_kaggle/`).** Harness 12/12 in both sessions; all 253 replays succeeded, 108 matched
per arm. Base 1/256. O 119, 113, 120 and N 106, 97, 103 of 256 (pooled 45.8% and 39.8%). **Test 1 passes** in all 3
seeds (p < 1e-33 each), as does the positive control. **Test 2 passes** (discordant 154/108, p 0.0053, O ahead in all 3 seed
pairs; per seed p 0.208, 0.113, 0.075). Reading: *offset successes distil better than noise successes, for these six
adapters.* Post hoc, not pre-registered: the difference rests on one state, 6/8 (O 50, N 7 of 96). Without it O has 302
and N 299 of 672 (p 0.89), and N is ahead on 6/12 and 7/33. So the supported conclusion is that distillation is not
specific to constant noise, as the hypothesis expected (O near N, about 40%); that offsets are the better teacher in
general is not shown. An independent recount (`checks/check_s4.py`) agrees on every number.

### Stage 2 S4 follow-up: where do O and N fail on 6/8? (protocol 2026-12-14, before any episode of this run)

S4's difference between O and N rests on one state, 6/8 (O 50, N 7 of 96; see S4's result). This run repeats those 192
episodes with a log of every step to see where each one fails. It explains S4's numbers and adds no new evidence on
O against N: same adapters, same episodes, one state.

**What suggested it (exploratory, after S4's result).** N's training episodes on 6/8 miss the first mug grasp and retry in
10 of 16, O's in 4 of 16 (Fisher p 0.073). On a local RTX 4090 (seeds 16-23, 24 episodes per arm) N missed the first
grasp in 24 of 24 and succeeded once; O missed 1 of 24 and succeeded 20 times. The same 48 episodes on Kaggle's T4s gave O 8
and N 5 successes, so the local rollouts do not describe S4's episodes, and the question has to be asked on T4s.

**Hypothesis.** In S4's T4 episodes too, N fails on 6/8 because it misses the first grasp of the mug: most of N's failures
follow a missed first grasp, and N misses it in more of its 96 episodes than O.

**Episodes.** O0-O2 and N0-N2 (S4's adapters, checked by sha256) on 6/8, seeds 16-47, as S4's evaluation:
`n_action_steps=10`, 520 steps, hard resets, sampled noise, no offset, Kaggle 2 x T4. The log (arm state, action, object
positions) only reads the simulator. Harness first, as S4.

**Rule (`analyze_s4_state68.py`; the definitions are those fixed for the local rollouts, before 47 of their 48).**
- *Gate:* step 16's harness reproduced (at least 11 of 12) in every session, and at least 176 of the 192 episodes have S4's exact success and step count (the harness's 11 of 12); otherwise
  not read.
- *First grasp:* the first gripper closing that lasts more than 5 steps; *missed* if the mug has not risen 3 cm within 40
  steps of it. *Furthest stage:* never lifted; lifted, not on plate; mug placed (within 5 cm of the plate's centre in x-y and
  at most 3 cm above its start, after a lift), pudding not; success.
- *Reading:* the hypothesis holds if more than half of N's failures have a missed first grasp and N misses more often
  than O. Otherwise: "the missed-first-grasp account does not describe S4's T4 episodes". Counts only, no test: six adapters
  on one state.

**What it cannot show.** That N learned the miss from its training episodes: the base policy is not run and nothing is
retrained with the missed-grasp episodes removed. Nothing beyond 6/8.

**Run** (`kaggle_s4_state68.ipynb`, built by `build_s4_state68_notebook.py`; `record_s4_state68.py`): input is the output
of `stage2-s4-offset-distillation` version 2. About 1 h for the episodes at S4's rate plus install and tests, about 2 h in all (an estimate).

**Local check (RTX 4090, code only).** On O1 and N0, seeds 24 and 25, the logged run gives the same success and step
count as `self_filtered_bc.py --stage eval` in 4 of 4 episodes. The analysis's rule gives the local diagnostic's
classification in 48 of 48.

**Result (2026-12-15, `swagatk/stage2-s4-state68-grasp` v1, one session; `week6/stage2_s4_state68/`).** Gate passed:
192 of 192 episodes reproduce S4's success and steps, harness reproduced; `validate_run.py` and an independent recount
agree. O: 50 successes, first grasp missed in 57 of 96; N: 7 successes, missed in 86 of 96, and 79 of N's 89 failures
follow a missed first grasp. **Reading: the hypothesis holds** for S4's T4 episodes. Descriptive, beyond the rule: O's
failures also mostly follow a miss (41 of 46), so the arms differ in how often they miss and in recovery: after a miss
the mug is lifted later in 56 of 57 (O) against 50 of 86 (N), and N never lifts it in 36 episodes (O: 1). The local
diagnostic's miss rate for O (1 of 24) did not carry over to the T4s.

## Second VLA: pi0 (protocol fixed 2026-12-16 at the commit `colab_pi0_main.ipynb` is pinned to, before any P1 episode)

Every result so far is on one checkpoint, SmolVLA. This asks whether the first one, that a constant noise found by
search solves initial states that sampling does not (steps 8, 11 and S2), also holds for a second flow-matching VLA.

**Policy.** `lerobot/pi0_libero_finetuned_v044` at `45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f`, `--rename_map '{}'`,
`n_action_steps=10`, 520 steps, hard resets, tokenizer `google/paligemma-3b-pt-224` at `35e4f46485` (lerobot loads its latest revision, so the notebook stops if that has moved), uncompiled (the checkpoint asks for `torch.compile`; `load_base_policy` turns it off, so
sampled and fixed noise run the same code). Chosen because published success on LIBERO-10 leaves room to fail: 43.4% at
10 executed actions (arXiv 2611.38676, Table 25), against 94.2% for pi0.5. All episodes on one GPU type, the one P0 ran on: a Colab L4 (P0 of record below), since
fixed-noise episodes differ between GPU types.

**Hypothesis.** On initial states where pi0 fails all of 32 sampled episodes, a fresh constant noise per episode (`repeat`)
succeeds more often than sampling at equal episodes. Expected size: SmolVLA's, about 5.5% against under 1% (S2's design
input). There is no pi0 evidence for that size.

**P0, cost and repeatability** (`colab_pi0_timing.ipynb`). The same 6 episodes (task 5, state 0, `sampled` and `repeat`,
ids 0-2) with one process, then again with as many processes at once as fit (`choose_parallel`: by GPU memory, 10,500 MiB
each, and host RAM, 20 GB each, at most 4; 2 on an L4, 3-4 on an A100), each a copy of one job, every copy checked
against the first stage; where only one fits, one process runs both jobs again. The report also gives P1-P3's hours at
these speeds (an upper bound). Every
episode is recorded, and go on only if every episode of the second stage repeats the first exactly: every executed
action bit for bit, the recorded states,
success and steps (the report prints GO or NO-GO). Its episodes count nowhere.
*First run, 2026-12-15 (Colab L4, `cbadbc7`, task 0 state 0, compared success and steps only):* 0.0789 s per step with one
process, 0.0851 per process with two at once (1.86 x the steps per hour), peak GPU 19,807 MiB for two, least host RAM
available 18.7 GB (`week6/pi0_second_vla/p0_colab_v1/pi0_timing.txt`). Its GO is not evidence: all 12 episodes ran out of
steps, so success and steps would match however differently the episodes moved. Hence the recordings and task 5, where
pi0 succeeded in 3 of 3 sampled episodes on the laptop. The wrapper check (`check_step5a.py`) runs on task 0: on task 5
the desk caddy's pose depends on the environment seed (1.8 mm between seeds 7 and 8 at state 0, none with the same seed;
`week6/noise_reachability_step7_kaggle/diag_fixture.py 5 0`, 2026-12-15), so the check that the seed changes nothing
fails there, as on task 8. P0 uses the same seeds in both stages; P1-P3 treat task 5 like task 8 (a scene that varies
with the seed, met by both arms alike).
*Smoke of this check, 2026-12-15 (Kaggle T4, `d319a45` with the changed analysis, builder and tests written over it,
`week6/pi0_second_vla/p0_kaggle_smoke/`, its builder there; not P0, which is on an L4 or A100):* the wrapper check passes on task
0, and the 6 episodes repeat bit for bit in a second process (`pi0_timing.txt`: actions, states, success and steps; 3 of
the 6 succeeded, so the episodes ended at different steps). 0.216 s per step on a T4, one process at a time.
*P0 of record, 2026-12-15 (Colab L4, `f6fb35d`, notebook pinned in `70e778e`, `week6/pi0_second_vla/p0_colab_v2/`):* GO.
One process 0.0752 s per step, two at once 0.0793 per process (1.90 x the steps per hour); peak GPU 9,659 MiB for one,
19,314 MiB for two; least host RAM available 18.8 GB with two. All 6 episodes of the second stage repeat the first:
every executed action bit for bit, the recorded states, success and steps; 3 of the 6 succeeded (311, 207 and 195 steps)
and 3 ran to 520 steps, so the check had episodes that ended at different steps. The report rerun locally is identical,
and a separate script that does not use the analysis finds all 12 recordings byte for byte equal in pairs (`CHECK.txt`).
P1-P3 therefore run on a Colab L4, two processes at once.

**Harness, every session, first (stops the run).** P0's 6 committed episodes (task 5 state 0, `sampled` and `repeat`, ids
0-2, `deep_noise_search.py`) and its 3 `sampled` ones again through `eval_noise_selection.py --policies base` (seeds
1000-1002, the program P1 runs): all 9 must equal P0's success and steps (`week6/pi0_second_vla/p0_colab_v2/one/`,
sha256-checked). The second part is P1's switched-off check: the two programs run the same `sampled` episode (both call
`run_episode` with nothing installed), so P1's program is checked on pi0 and the L4 before any P1 episode. A session
that dies inside its harness has it set aside (`harness/_aborted_session<k>`); its episodes count nowhere.
`check_step5a.py` runs on task 0 every session, as in P0.

**P1, base rate.** 10 tasks x initial states 0-29 x 1 sampled episode (300) through `eval_noise_selection.py --policies
base`, one seed per task, 71000 + t (the same seed on a task's 30 states; ten states per process, since a pi0 process
takes about 2.7 min to load, P0's memory trace). *Gate:* 99 to 162 successes of 300 (33% to 54%), within about 10 points
of the published 43.4%; otherwise the stack is checked before going on (FAIL-006). The published number may use other
initial states and episode counts, so the gate is wide.

**P2, screen.** States that failed in P1, in rounds over the tasks, lowest state first, at most 40 states. The i-th has
`sampled` ids 80000 + 40i + j: j = 0-7, then j = 8-31 for the first 20 at 0 of 8 (in screen order). *Eligible:* 0 of 32.
Up to 8 are selected in the same rounds, after `check_scene.py` (one fixed noise, two environment seeds, 120 steps, as in
step 8): no body may move, except the fixtures LIBERO places at random at every reset, on the five tasks that have
them: task 2's stove and task 5's desk caddy move with the environment seed, task 3's cabinet and wine rack, task 8's
stove (FAIL-010) and task 9's microwave move even with the same seed (`diag_fixture.py`, state 0,
`week6/pi0_second_vla/fixture_check.txt`, 2026-12-16; tasks 0, 1, 4, 6 and 7 have no such fixture and nothing moved).
Both arms meet that variation alike, as task 8 did in steps 1, 6 and 7; on tasks 2 and 5 an episode's scene is fixed by
its seed, and the arms share seeds, so each pair of episodes meets the same scene. Found by the fresh-context review
(2026-12-16): a rule allowing only tasks 5 and 8 would have dropped every state of tasks 2, 3 and 9.

**P3, the test.** 40 `repeat` and 40 `sampled` episodes per selected state, the same new ids in both arms: 90000 + 100e +
j (e = place in the selection, j = 0-39), episode seed 1000 + id, blocks of 10 ids per process, the arms interleaved.
P1's and P2's episodes do not count. Fewer than 4 selected states: P3 does not run.

**Rule.** *Gate:* at least 4 selected states, otherwise not read. *Test:* `repeat` above `sampled`, exact stratified by
state (`stratified_tests`), one-sided, 0.05. *Reported:* counts per state, coverage, the pooled rates with exact intervals,
leave-one-state-out p. *Reading:* a pass is "constant noise found by search also solves resistant states of pi0";
a fail is "not shown for pi0", not "absent".

**Power** (`calibration/pi0_power.py`, `week6/pi0_second_vla/power.txt`; assumed equal rates, an estimate). With sampling at
0.4%: 8 states, 0.99 at a `repeat` rate of 5.5%, 0.77 at 3%, 0.45 at 2%; 4 states, 0.81, 0.34 and 0.13. So a fail with few states
or a small effect says little.

**Cost (an estimate from P0's measured speed).** P1 300 episodes, P2 at most 800 (40 x 8 + 20 x 24),
P3 640: at most 1,740. At P0's 0.0793 s per step per process with two at once, every episode at 520 steps, that is at most
10.0 h of episodes (`pi0_timing.txt`); loading pi0 adds about 2.7 min per process (P0's memory trace), about 210
processes at most, so at most about 15 h with two at once, plus about 20 min of setup per Colab session (install, tests,
checkpoint; not measured). Several sessions, resumed from Google Drive.

**Code.** `analyze_pi0_main.py` (harness, P1 gate, screen order and ids, scene rule, selection, P3 ids, provenance: one
commit, clean trees, `NVIDIA L4` only, pi0 at its revision with `rename_map {}`; the rule and the report;
`tests/test_analyze_pi0_main.py`), `build_colab_pi0_main_notebook.py`, which writes `colab_pi0_main.ipynb` pinned to a
clean commit (`tests/test_build_colab_pi0_main_notebook.py` runs its cells from the resume cell to the end, two sessions,
against a fake episode program). Episodes run through `deep_noise_search.py`, `eval_noise_selection.py` and
`check_scene.py` unchanged. The first-grasp result and S4 say nothing about pi0.

**Checks so far (local RTX 4090).** `check_step5a.py` on pi0 passes all eight checks (the base's own noise, fixed, gives its
chunk bit for bit). The timing notebook's one-process cells and its analysis run end to end; two processes at once are
not tested (this laptop has too little RAM).

**Result, run 1 (2026-12-17; Colab NVIDIA L4, code `1b746db`, two sessions; files `week6/pi0_second_vla/main_run1/`,
checks in its `CHECK.txt`).** Harness: P0's 9 episodes equal in both sessions. P1: 147 of 300 (49.0%, exact 95%
43.2-54.8%), inside the gate 99-162; per task 9, 19, 22, 19, 9, 20, 9, 9, 9, 22 of 30. P2: 40 failed states screened
(the first 4 of each task); 36 succeeded at least once in 8 `sampled` episodes; the other 4 (task 0 state 4, task 7
states 2 and 3, task 9 state 4) succeeded 2, 4, 1 and 7 times in the next 24. No state failed all 32, so none was
selected and P3 did not run. **Reading: not read** (0 selected states, fewer than 4): for pi0 the question has no
states to be asked on within this screen; this says nothing for or against constant noise. Only 40 of P1's 153 failed
states were screened. The published pi0 number to compare the 49% with is the one this protocol was chosen on: 43.4% on
LIBERO-10 at 10 executed actions (arXiv 2611.38676, Table 25; see "Chosen because" above), inside P1's exact 95%
interval; that it is the same checkpoint is not confirmed. The checkpoint's model card reports no LIBERO result, and
the openpi LIBERO README and the LeRobot LIBERO docs report only pi0.5 (92.4% and 96.0% on LIBERO-10; checked
2026-12-17). (Corrected 2026-12-18: an earlier version of this sentence said that no published pi0 number exists,
overlooking the citation above.) The `lerobot-eval` cross-check below asks whether 49% is the checkpoint or this
harness.

**Cross-check of P1 against `lerobot-eval` (protocol fixed 2026-12-17, before any episode; `colab_pi0_lerobot_eval.ipynb`).**
*Question:* is P1's 147 of 300 the checkpoint or this harness? *Run:* `baseline_performance/evaluate_all.py` (LeRobot's
own `lerobot-eval`, one process per task) with the same checkpoint at `45dcc8fc…` (local snapshot), `n_action_steps`
10, episode length 520, 256 x 256 images, no rename map and `torch.compile` off (the checkpoint asks for it;
`vla_core/policy.py` turns it off, so P1 ran without it; `evaluate_all.py --compile_model false`), all as P1; tasks
0-9, `--n_episodes 30` with batch size 1, so episode i starts from initial state i: P1's 300 (task, state) pairs, one
episode each; `--seeds 0`; Colab NVIDIA L4, two processes at once; P1's package versions (checked). A one-episode
smoke run (task 0, `_smoke/`, not analysed) goes first; a task that crashes stops the run.
*What still differs from P1* (each a candidate cause if the reading is "differs"): the rollout loop; the seeds
(lerobot-eval seeds the env with i for episode i and torch once per process, P1 seeds both per episode from
71000 + t), so the noise draws and the fixture positions on tasks 2, 3, 5, 8 and 9 differ; lerobot-eval turns on TF32
matmuls and `cudnn.benchmark` (`lerobot_eval.py`), which P1 never does, and pi0's vision tower runs in float32; 30
episodes per process (P1: 10); lerobot-eval renders videos of episodes 0-9 (no effect on physics). The pre- and
post-processors are LeRobot's own in both (`vla_core/policy.py` builds the same chain).
*Rule (`analyze_pi0_lerobot_eval.py`):* pair each (task, state) with P1's episode; exact two-sided McNemar test and
exact 95% interval of the paired difference. **differs** if p < 0.05: no pi0 rate is reported until the cause is
found. **agrees** if p >= 0.05 and the interval lies within +-10 points: 49% stands as the checkpoint's rate in this
setting. **inconclusive** otherwise (p >= 0.05, interval beyond +-10 points): no difference detected and none
excluded; P1's rate is reported only with that caveat. Reported with both rates, exact 95% intervals, the paired
difference and its interval, and per task. Power (an estimate, `week6/pi0_second_vla/lerobot_eval_power.txt`): 80%
or more for a difference of 10 points if 100 of the 300 pairs disagree, 12 points if 150 do; 8 points only 47-62%.
*Cost (an estimate):* about 1.5-2 h on the L4 plus setup.

**Result, cross-check run 1** (Colab L4, code `2befce5`, one session, 96 min; files in
`week6/pi0_second_vla/lerobot_eval_run1/`, checks in its `CHECK.txt`). `lerobot-eval`: 130 of 300 (43.3%, exact 95%
37.6-49.1%); P1: 147 of 300 (49.0%, 43.2-54.8%). Paired by (task, state): both 81, P1 only 66, `lerobot-eval` only
49, neither 104; difference `lerobot-eval` - P1 -5.7 points (exact 95% -12.7 to +1.7), exact McNemar p = 0.135. Per
task (P1, `lerobot-eval`) of 30: 9/11, 19/13, 22/21, 19/22, 9/5, 20/18, 9/9, 9/3, 9/9, 22/19. **Reading:
inconclusive**: no difference detected, but one of up to 12.7 points (lower in `lerobot-eval`) is not excluded. So
pi0's P1 rate of 49% is reported only with this caveat. `lerobot-eval` did not give a higher rate, so there is no sign
that this harness lowers pi0's success.

## Second VLA: pi0.5, P1 (DRAFT 2026-12-18; fixed at the commit its notebook is pinned to, before any episode)

*Why.* pi0's P2 found no resistant state: all 40 screened failed states succeeded within 32 sampled episodes (reading
"not read", above). pi0.5 fails far less often (published 94.2% on LIBERO-10 at 10 executed actions, arXiv 2611.38676,
Table 25; 96.0% in the LeRobot LIBERO docs), and the guess, not yet evidence, is that a strong policy's rare failures
are more often tied to the state. P1 measures pi0.5's base rate and which states fail; P2 and P3 follow pi0's protocol
only if P1 leaves enough failed states.

**Policy.** `lerobot/pi05_libero_finetuned_v044` at `7152f13e34c6c115d808aea0e5d08aca74eac14b` (licence gemma, not
gated, 7.5 GB), `--rename_map '{}'` (its cameras are `observation.images.image` and `image2`, plus one empty camera, as
pi0's), `n_action_steps=10` (the checkpoint says 50; 10 as for pi0 and SmolVLA and as the published 94.2%), 520 steps,
hard resets, tokenizer `google/paligemma-3b-pt-224` at `35e4f46485` (the checkpoint's preprocessor names it; the notebook
stops if the revision has moved), uncompiled (the checkpoint asks for `torch.compile` with `max-autotune`;
`load_base_policy` turns it off, as for pi0). Same noise shape as pi0 and SmolVLA, 50 x 32, 10 flow steps. Colab
NVIDIA L4 only, two processes at once (pi0 is the same size, 2B + 300M; P0 of record above), lerobot at `b6ec006`.

**Known code gap (not needed for P1).** pi0.5 calls `model.sample_actions(images, img_masks, tokens, masks,
states=..., state_masks=...)`, by keyword (`modeling_pi05.py`, `select_action` and `sample_actions`), where pi0 and
SmolVLA pass `state` by position. Every fixed-noise wrapper here (`noise_processes.py`, `noise_selection.py`,
`noise_steering.py`) takes `state` by position, so any `repeat` episode on pi0.5 would stop with a TypeError at its first
inference. P1 runs `sampled` episodes with nothing installed, so it does not depend on this. Before P2, the wrappers
accept both calls, with tests on both signatures, and `check_step5a.py` passes on pi0.5 (the base's own noise, fixed,
gives its chunk bit for bit) on the L4.

**Harness, every session, first (stops the run).** 3 `sampled` episodes, task 5 state 0, seeds 1000-1002, through
`eval_noise_selection.py --policies base` (P1's program). Session 0 runs them twice in two processes at once; success
and steps must match between the two (pi0.5 has no P0; this is its repeatability check on the L4). Every later session
runs them once more and must match session 0. A session that dies inside its harness is set aside, as for pi0.

**P1, base rate.** 10 tasks x initial states 0-29 x 1 `sampled` episode (300) through `eval_noise_selection.py
--policies base`, seed 71000 + t on all of task t's states, ten states per process: pi0's P1 exactly, so each
(task, state) episode can be set beside pi0's. *Gate:* at least 252 of 300 (84.0%, 10 points below the published
94.2%); below that the stack is checked before anything else (FAIL-006). No upper gate.
*Then:* P2 runs only if at least 8 states fail (`week6/pi05_second_vla/p1_design.txt`, an estimate: 0.997 likely at
94.2%, 0.91 at 96%, 0.68 at 97%, 0.25 at 98%). With fewer, the reading is "pi0.5 fails too rarely here for the
question", and nothing more is run on it.

**P2 and P3, if P1 allows (their own commit, after the wrapper fix).** As pi0's: screen every failed state (at most 40),
`sampled` ids 80000 + 40i + j, j = 0-7, then j = 8-31 for each state at 0 of 8; eligible at 0 of 32; scene rule and
fixtures as for pi0; P3 40 `repeat` and 40 `sampled` per selected state (at most 8), ids 90000 + 100e + j; gate 4
states; exact stratified test, one-sided, 0.05. *Reading, not a test (stated now):* the share of screened failed
states at 0 of 8, set against pi0's 4 of 40, with exact intervals; with about 8-17 failed states it can show only a
large difference.

**Reported from P1.** Successes of 300 with the exact 95% interval and per task; the failed (task, state) list; beside
pi0's P1, the paired table on the same 300 (task, state) pairs and how many of pi0.5's failed states pi0 also failed.

**Cost (an estimate, from pi0's P0 speed, 0.0793 s per step per process with two at once).** At most 300 x 520 steps
= 1.7 h of episodes with two processes at once, plus about 2.7 min to load each of 30 processes (0.7 h with two at
once), plus the harness and about 20 min of setup: under 3 h, one Colab session. Successful episodes end early, so
less.

**Code.** `analyze_pi05_p1.py` (harness, gate, failed-state list, the paired table beside pi0's committed P1 (its
files sha256-checked), provenance: one clean commit, `NVIDIA L4` only, pi0.5 at its revision with `rename_map {}`,
n_action_steps 10, 520 steps; `tests/test_analyze_pi05_p1.py`), `build_colab_pi05_p1_notebook.py`, which writes
`colab_pi05_p1.ipynb` pinned to a clean commit (`tests/test_build_colab_pi05_p1_notebook.py` runs its cells from the
resume cell to the end against a fake episode program: two sessions, an unfinished harness set aside, a harness that
does not repeat, out of time). The notebook also stops if the checkpoint's preprocessor names another tokenizer, or if
fewer than two processes fit (the first harness runs two at once). Episodes run through `eval_noise_selection.py`
unchanged; the checkpoint is pinned as pi0's is, by downloading its revision and passing the local snapshot as
`--policy_path`. The first session whose harness remains runs `a` and `b`; a session that died inside its harness is
set aside, as for pi0, and the next one runs both again.

**Result, P1 run 1** (Colab L4, code `870c55a`, one session, under 2 h; files in `week6/pi05_second_vla/p1_run1/`,
checks in its `CHECK.txt`). Harness: session 0, `a` and `b` equal on all 3 episodes. P1: 285 of 300 (95.0%, exact 95%
91.9-97.2%), gate passes; the published 94.2% is inside the interval. Per task of 30: 30, 30, 30, 29, 30, 30, 29, 29,
20, 28. Failed states (15): 3/23, 6/14, 7/3, 8/2, 8/5, 8/6, 8/7, 8/8, 8/9, 8/10, 8/12, 8/13, 8/21, 9/10, 9/24. Beside
pi0's P1 on the same 300 pairs: both 143, pi0.5 only 142, pi0 only 4, neither 11; pi0 also failed 11 of pi0.5's 15
failed states. **Reading: 15 failed states (>= 8), so P2 may run**, after the wrapper fix and `check_step5a.py` on
pi0.5 (above). 10 of the 15 failed states are on task 8, so a P2 on pi0.5 would mostly measure that one task.

## Second VLA: pi0.5, P2 and P3 (DRAFT 2026-12-18; fixed at the commit its notebook is pinned to, before any episode)

*Question, as for pi0.* On initial states where pi0.5 fails all of 32 sampled episodes, does a fresh constant noise
per episode (`repeat`) succeed more often than sampling at equal episodes? *Expected size:* SmolVLA's, about 5.5%
against under 1% (S2's design input); there is no pi0.5 evidence for it. *Reading, not a test (stated in P1's
protocol, above):* the share of screened failed states at 0 of 8 beside pi0's 4 of 40, with exact intervals.

**Input.** P1 run 1's 15 failed states (`week6/pi05_second_vla/p1_run1/`, its per-episode files sha256-checked by the
analysis). The policy and every run setting are P1's: `lerobot/pi05_libero_finetuned_v044` at `7152f13e…`,
`--rename_map '{}'`, `n_action_steps=10`, 520 steps, hard resets, tokenizer at `35e4f46485`, uncompiled, Colab NVIDIA
L4 only, two processes at once, lerobot at `b6ec006`.

**Wrapper fix (before any `repeat` episode).** pi0.5 calls `model.sample_actions(images, img_masks, tokens, masks,
states=..., state_masks=...)` with `states` None (its state is written into the prompt), where SmolVLA and pi0 pass
`state` fifth by position. `sampler_call.py` takes the batch size and device from the state when it is passed by
position, as before, and otherwise from the language tokens; the fixed-noise wrapper (`deep_noise_search.py`,
used by `repeat`, `check_scene.py` and `check_step5a.py`), the noise processes and noise selection now take any
positional arguments (at most five, so a noise cannot be passed by position) and pass the rest through unchanged.
Steering and the first-feature recorder build features from the state and refuse pi0.5's call. Tests:
`tests/test_sampler_call_pi05.py`, a fake with pi0.5's signature and noise draw (the fixed noise reaches every
call, the base's own noise fixed gives its chunk exactly, refusals), and a source check of the installed lerobot's
three signatures and call sites; the existing wrapper tests pass unchanged. Not yet run on the real pi0.5: the
harness below is the first.

**Harness, every session, first (stops the run).** (1) P1's 3 harness episodes again (task 5 state 0, seeds
1000-1002, `eval_noise_selection.py --policies base`): success and steps equal to P1 run 1's session 0 `a`
(committed, sha256-checked). (2) `check_step5a.py` on task 0 passes all its checks: the base's own noise, fixed, gives
its chunk bit for bit on pi0.5 through the fixed wrapper, a fixed noise repeats across torch seeds and reaches a
second inference, the environment seed does not change a fixed-noise chunk, jitter does. (3) 3 `repeat` episodes,
task 5 state 0, ids 0-2 (`deep_noise_search.py`): session 0 runs them twice in two processes at once and success and
steps must match (pi0.5 has no P0, so this is its repeatability check with fixed noise); every later session runs them
once and must match session 0. A session that dies inside its harness is set aside (`harness/_aborted_session<k>`);
its episodes count nowhere.

**P2, screen (pi0's rule).** P1's failed states in rounds over the tasks, each task's lowest state first: 3/23, 6/14,
7/3, 8/2, 9/10, 8/5, 9/24, 8/6, 8/7, 8/8, 8/9, 8/10, 8/12, 8/13, 8/21 (`analyze_pi0_main.round_robin` on P1 run 1;
all 15, under pi0's cap of 40). The i-th (from 0) has `sampled` ids 80000 + 40i + j, episode seed 1000 + id: j = 0-7,
then j = 8-31 for every state at 0 of 8 (pi0's cap of 20 is not reached). *Eligible:* 0 of 32. Up to 8 are selected in
rounds over the tasks, lowest state first, after `check_scene.py` (one fixed noise, two environment seeds, 120 steps):
no body may move except the fixtures LIBERO places at random (pi0's list, `fixture_check.txt`: task 3's cabinet and wine
rack, task 8's stove and task 9's microwave move even with the same seed; tasks 6 and 7 have none). Both arms meet that
variation alike. 10 of the 15 states are on task 8, so the selection, and P3, may be mostly task 8.

**P3, the test (pi0's rule).** 40 `repeat` and 40 `sampled` episodes per selected state, the same new ids in both arms:
90000 + 100e + j (e = place in the selection, j = 0-39), episode seed 1000 + id, blocks of 10 ids per process, the arms
interleaved. P1's and P2's episodes do not count. Fewer than 4 selected states: P3 does not run.

**Rule (pi0's).** *Gate:* at least 4 selected states, otherwise **not read**. *Test:* `repeat` above `sampled`, exact
stratified by state (`stratified_tests`), one-sided, 0.05. *Reported:* counts per state, the pooled rates with exact
intervals, leave-one-state-out p, the share of P2's states at 0 of 8 beside pi0's 4 of 40, and how many selected
states are on task 8. *Reading:* a pass is "constant noise found by search also solves resistant states of pi0.5"; a
fail is "not shown for pi0.5", not "absent". With most selected states on one task, a pass speaks mainly for that task.

**Power** (pi0's design, so pi0's table applies: `week6/pi0_second_vla/power.txt`; an estimate, assumed equal rates).
With sampling at 0.4%: 8 states, 0.99 at a `repeat` rate of 5.5%, 0.45 at 2%; 4 states, 0.81 and 0.13. Only 15 states
are screened, so fewer than 4 eligible is a likely outcome.

**Cost (an estimate from P1 run 1's logs: 0.0931 s per step per process with two at once, failed episodes about 46 s;
P1 took 1.9 h for 300 episodes in 32 processes).** P2 at most 480 episodes (15 x 8 + 15 x 24), P3 at most 640, so at most
1,120 plus about 12 harness episodes per session. At 520 steps each that is at most 7.5 h of episodes with two at once,
plus loading, about 3 min per process from P1's wall time (an estimate that includes setup): about 140 processes at
most, 3.5 h with two at once. At most about 11 h, likely two Colab sessions, resumed from Google Drive. A screen that
selects fewer than 4 states ends after P2: at most about 5 h.

**Code.** `analyze_pi05_main.py`: P1's failed states and harness episodes from the committed run 1 files and pi0's
4 of 40 from its committed report (all sha256-checked), then `analyze_pi0_main`'s screen ids, scene rule, selection,
P3 ids and rule unchanged (the reading named for pi0.5); harness (1)-(3); provenance as P1's
(`analyze_pi05_p1.check_provenance`, with this protocol's folders; a P1 folder in the run is refused). Gates for the
notebook: `harness`, `screen`, `second`, `select`. `tests/test_analyze_pi05_main.py`: the screen order and ids on the
committed P1, a changed committed file refused, each harness part failing on one episode, provenance refusals, 3 and 4
selected states, exact p by hand (one `repeat` success per state and none sampled: 0.5^4 = 0.0625 fails, 0.5^5 passes).
`build_colab_pi05_main_notebook.py` writes `colab_pi05_main.ipynb` pinned to a clean commit; every process's log must
show a clean weight load (P1's guard), `check_step5a` included. `tests/test_build_colab_pi05_main_notebook.py` runs the
cells from the resume cell to the end against a fake of the four programs: two sessions, an unfinished harness set
aside, fewer than 4 selected, a harness that does not repeat, a failed wrapper check, weights that did not load, out of
time. Episodes run through `deep_noise_search.py`, `eval_noise_selection.py` and `check_scene.py` with the wrapper fix
above, and nothing else changed.

**Result, P2 run 1** (Colab L4, code `eaae157`, one session, 2.0 h; files in `week6/pi05_second_vla/main_run1/`,
checks in its `CHECK.txt`). Harness: `check_step5a` passed all checks on pi0.5; base equal to P1's harness on 3 of 3;
`repeat_a` and `repeat_b` equal on 3 of 3. P2 screen, successes of 8 sampled episodes per state: 3/23 8, 6/14 6, 7/3 7,
8/2 0, 8/5 5, 8/6 4, 8/7 7, 8/8 7, 8/9 2, 8/10 5, 8/12 5, 8/13 3, 8/21 5, 9/10 5, 9/24 7. Only 8/2 was at 0 of 8; its 24
further episodes gave 8 successes, so 0 states were eligible (0 of 32), none selected, and no scene check or P3 ran.
**Reading: not read, 0 selected states (< 4).** Share of screened states at 0 of 8: pi0.5 1/15 (exact 95% 0.2-31.9%),
pi0 4/40 (2.8-23.7%); the protocol has no test of this difference. Described, not tested: 14 of pi0.5's 15 failed P1
states were solved by at least one of 8 sampled noises, so pi0.5 on LIBERO-10 offers no states on which to compare
constant against sampled noise under this protocol.

## Third VLA: X-VLA, P1 (DRAFT 2026-12-20; fixed at the commit its notebook is pinned to, before any episode)

*Why.* pi0's P2 found no resistant state among 40 screened, and pi0.5's none among 15: almost every failed state of
both was solved by some sampled noise (readings "not read", above). X-VLA is a third architecture (Florence-2 encoder,
soft-prompted flow-matching head, absolute end-effector actions), published at 91.0% on LIBERO-Long at 10 executed
actions (arXiv 2611.38676, Section 4.3 and Table 25). P1 measures its base rate and which states fail, on pi0's and
pi0.5's 300 (task, state) pairs and seeds. *Expectation, stated now:* about 27 failed states at 91.0%; given pi0.5's
P2, P3 may again have fewer than 4 eligible states. P1 is the cheap check before any P2 code.

*Not yet guarded for X-VLA (P2 work, not used by P1):* `vla_core/residual.py` clips to [-1, 1] and `action_offset.py`
scales offsets by delta-action spreads; both assume relative actions.

**Policy.** `lerobot/xvla-libero` at `8e6aeef01f634f5d3b5be4340328f19cc2c25a65` (Apache-2.0, not gated, 3.5 GB, 0.9B),
`--rename_map '{}'` (its cameras are `observation.images.image` and `image2`, plus one empty camera), `n_action_steps=10`
(the checkpoint says 30; 10 as for the other three VLAs and as the published 91.0%), 520 steps (lerobot's docs use 800;
520 as for the others), hard resets, tokenizer `facebook/bart-large` at `cb48c1365b` (the checkpoint's preprocessor
names it; the notebook stops if the revision has moved), domain id 3 (LIBERO; the checkpoint's preprocessor sets it
after lerobot's env step, which sets 0). Noise shape 30 x 20 (`ee6d` action space), 10 flow steps. Colab NVIDIA L4
only, two processes at once (the parallel rule of pi0, conservative for a smaller model), lerobot at `b6ec006`.

**Absolute control.** X-VLA outputs absolute end-effector targets (position, 6D rotation turned into axis-angle by
lerobot's X-VLA env postprocessor, gripper); lerobot runs it with `--env.control_mode=absolute`. Before this change
`vla_core.envs.libero_env_config` never set a control mode, so X-VLA would have run silently on relative (delta)
control. Now `libero_env_config(control_mode=...)` passes it to lerobot's `LiberoEnv`; `vla_core.policy.policy_control_mode`
reads the checkpoint's type (`absolute` for `xvla`, `relative` for every other); `eval_noise_selection.py`,
`deep_noise_search.py`, `check_scene.py` and `check_step5a.py` build their env with it and write it to every provenance
record (`control_mode`); `load_base_policy` refuses an env config whose mode does not match the policy type, so any
other program fails loudly on X-VLA instead of running the wrong control. The record only repeats the setting, so the
three episode programs also pass it to `run_episode`, which reads the simulator's arm controllers (`use_delta`) after
every reset, before the first action, and stops the process if they are in another mode
(`vla_core.envs.controller_control_mode`); `eval_noise_selection.py` prints `control=<mode>` on every episode line after
that check. SmolVLA, pi0 and pi0.5 runs are unchanged (relative, as before, now also checked in the simulator).

**Noise.** X-VLA ignores the `noise` argument and draws its flow start with `torch.randn` inside
`XVLAModel.generate_actions`. `vla_core/xvla.py` gives its model a `sample_actions(input_ids, image_input, image_mask,
domain_id, proprio, noise=None, steps=None)`, lerobot's loop line for line with the start taken from `noise` when
given and drawn by the same `torch.randn` call otherwise, and routes the policy's chunk through it. Both are class
methods of a subclass swapped onto the two instances (no lerobot edit, no instance attribute), so the fixed-noise
wrappers install and uninstall exactly as on SmolVLA; the state, `proprio`, is fifth by position, as for SmolVLA and
pi0. `load_base_policy` installs it for every X-VLA. The source of lerobot's two copied methods is pinned by sha256 in
a test. Noise selection needs `denoise_step`, which X-VLA lacks, and stops on it (no protocol here uses it). P1 runs
`sampled` episodes with no wrapper installed, through this path; with no noise given it draws the same numbers and
returns the same chunk as lerobot's own code (`tests/test_xvla_sampler.py`). `model.sample_noise` is X-VLA's own draw
(same call and dtype), so `check_step5a.py` runs on X-VLA unchanged.

**Adapter check, every session, before the harness (stops the run).** `check_step5a.py --task_id 0` on the real X-VLA
on the L4: the base's own noise, fixed, gives its chunk bit for bit; a fixed noise repeats across torch seeds and
reaches a second inference; another noise and jitter change the chunk; the environment seed does not. P1 runs no
wrapper, but this is the first run of X-VLA on this stack (the local GPU was busy, so no local smoke run was made),
and P2 needs it.

**Harness, every session, first (stops the run).** pi0.5 P1's exactly: 3 `sampled` episodes, task 5 state 0, seeds
1000-1002, through `eval_noise_selection.py --policies base`; session 0 runs them twice in two processes at once and
they must agree in success and steps; every later session runs them once more and must match session 0; a session that
dies inside its harness is set aside. The notebook also stops if a harness log shows a key warning or an episode line
without `control=absolute` (X-VLA's loader is strict, so a key mismatch already stops the process).

**P1, base rate.** 10 tasks x initial states 0-29 x 1 `sampled` episode (300) through `eval_noise_selection.py
--policies base`, seed 71000 + t on all of task t's states, ten states per process: pi0's and pi0.5's P1 exactly.
*Gate:* at least 243 of 300 (81.0%, 10 points below the published 91.0%); below that the stack is checked before
anything else (FAIL-006). No upper gate. *Then:* P2 may run only if at least 8 states fail (pi0.5's rule;
`week6/xvla_third_vla/p1_design.txt`, an estimate: 1.000 likely at 91.0%, 0.984 at 95%, 0.680 at 97%), after
`check_step5a.py` passes on X-VLA; P2 and P3 would follow pi0.5's protocol in their own commit. With fewer, the reading
is "X-VLA fails too rarely here for the question".

**Reported from P1.** Successes of 300 with the exact 95% interval and per task; the failed (task, state) list; how
many failures ran to the 520-step limit and how many ended earlier (lerobot's docs run X-VLA for 800 steps, so a
failure at the limit may be a slow episode cut short; descriptive); beside pi0's and pi0.5's committed P1 (sha256-checked), the paired table on the same 300 pairs and how many of X-VLA's failed
states each also failed. Descriptive: no test is stated on these.

**Cost (an estimate, from pi0.5's P1 run 1: 1.9 h for 300 episodes on the L4 with two at once; X-VLA is smaller, not
yet timed).** Under 3 h, one Colab session.

**Code.** `vla_core/xvla.py` (sampler and control-mode map), `vla_core/envs.py` and `vla_core/policy.py` (control mode,
the loader's check and install), the four programs above (control mode in the env and the record),
`analyze_xvla_p1.py` (pi0.5 P1's harness, folders and settings, plus X-VLA's revision, absolute control and lerobot
`b6ec006` in every record; gate 243; failures at the step limit; beside pi0 and pi0.5; `tests/test_analyze_xvla_p1.py`), `build_colab_xvla_p1_notebook.py`, which
writes `colab_xvla_p1.ipynb` pinned to a clean commit (`tests/test_build_colab_xvla_p1_notebook.py` runs its cells from
the resume cell to the end against a fake episode program: two sessions, an unfinished harness set aside, a harness
that does not repeat, a key warning, a harness episode not on absolute control, a failed gate, out of time). The notebook also
checks the checkpoint's type (`xvla`, `ee6d`, chunk 30), its tokenizer and its domain id step (3), and runs
`check_step5a.py` before the harness (a failed check is also tested).

**Result, X-VLA P1 run 1: stopped at the adapter check** (Colab L4, code `11c54ed`, 2026-12-20; no harness or P1
episode ran). `check_step5a.py --task_id 0` on the real X-VLA: the base's own noise, fixed, gave its chunk bit for bit
(max |diff| 0); a fixed noise repeated across torch seeds and reached a second inference; the environment seed did not
change a fixed-noise chunk; jitter changed it (max |diff| 0.000356); `repeat` noise 1 against 0 changed it by 0.00386;
but `full` noise 1 against 0 changed it by only 0.000586, under the check's 0.001, so the check failed and the run
stopped as designed. The adapter works (the noise reaches the model); the noise moves X-VLA's chunk very little at
this one observation (the check's maximum is over all 20 raw ee6d outputs of the queued actions, so xyz targets, in metres, moved at most 0.6 mm). The threshold is not changed
after the fact; the measurement below decides what happens next.

## X-VLA: how much does the noise move the actions? (protocol 2026-12-20, before any measurement)

*Why.* The only number so far is one observation (above). Before P1 (about 3 h of L4) or anything on X-VLA, measure
how far a different noise moves the hand, for X-VLA and, on the same footing, for pi0.5 and
SmolVLA, whose noise is known to matter (their P2 screens and step 1). *Hypothesis, stated now:* X-VLA's spread is at
least ten times smaller than pi0.5's and SmolVLA's at most observations.

**Observations.** For each policy, tasks 0-9, initial state 0, seed 71000 + t (P1's first episode of each task), the
policy's own `sampled` rollout through `run_episode` (control mode checked in the simulator); the observation is
taken at steps 0, 50 and 150 (each at a chunk boundary with 10 executed actions), as far as the episode lasts (it
ends at success), so at most 30 per policy. Step 0 is the same observation for all three policies; later ones are
each policy's own.

**Noises.** At each observation, `full` noises 0-31 (`deep_noise_search.make_noise`, each policy's own shape),
installed with the fixed-noise wrapper; for each, the 10 executed actions of the chunk in env units (`BasePolicy.act`
ten times: one inference, then lerobot's queue, through every processor), executed in the simulator restored to the
observation's state (MuJoCo state, gripper actuation, step counter and time; a hash of it on every line, one per
observation; the first noise is executed twice and must give identical positions).

**Metric (measured hand position).** The hand's position (the OSC controller's measured end effector) after
k = 1..10 executed steps, per noise. Spread at an observation: s_k = sqrt(mean over x, y, z of the sample variance
across the 32 noises), in mm; s = s_10 (end of the executed chunk); also max over k. Reported too: the number of
observations where the 32 noises disagree on the gripper (open or close) at any of the 10 steps, and the spread of
the *commanded* position (absolute: `action[:3]`; relative: the running sum of the deltas with robosuite's scaling),
not read.

*Amended 2026-12-20, before any Colab data.* The first version measured the commanded position. The fresh review
showed that is not fair between control modes: in delta mode robosuite's OSC sets each step's goal from the measured
hand position plus the scaled delta, so the part of a delta the arm does not reach in that step is dropped, and the
sum of deltas overstates the motion (on 9 recorded SmolVLA episodes the hand moved a median 0.08-0.23 of the summed
deltas over 10 steps), while an absolute target stays put. That would have inflated pi0.5's and SmolVLA's spreads
against X-VLA's by about the factor of the reading's 0.1. Measuring the hand treats both modes the same. A local CPU
smoke run of the amended program (task 0, steps 0 and 10, 4 noises; not a result) gave a measured end-of-chunk spread
of about 1.1-1.4 mm for SmolVLA (about 8.8 mm commanded for 2 noises) and about 0.04 mm for X-VLA. Because SmolVLA's
value sits at the first version's 1 mm floor for "not read", which was meant only to catch a metric that shows
nothing for the references, the floor was lowered to 0.1 mm (the restored simulator repeats exactly, so any spread
is real); the other thresholds are unchanged. This change was made after seeing that smoke run.

**Reading, stated now (on s, per policy: median and maximum over its observations).**
- *X-VLA nearly noise-insensitive:* X-VLA's maximum s < 1 mm and its median s < 0.1 x the smaller of pi0.5's and
  SmolVLA's medians. X-VLA is then closed for constant-noise reachability (nothing to reach); written up, no P1.
- *X-VLA noise-sensitive:* X-VLA's median s >= 0.5 x pi0.5's median. P1 may run, with check_step5a's "another noise"
  threshold set for X-VLA from this measurement, in its own commit before any episode.
- *Otherwise:* reported as in between; the user decides.
- *Not read* if pi0.5's or SmolVLA's median s is under 0.1 mm (the metric would not show the noise effect known for them).

**Settings.** X-VLA `lerobot/xvla-libero` @ `8e6aeef` (absolute control); pi0.5
`lerobot/pi05_libero_finetuned_v044` @ `7152f13` and SmolVLA `lerobot/smolvla_libero` @ `a24f1f3` (relative control;
SmolVLA with its camera renaming, the others `{}`); n_action_steps 10; one process per policy, every policy's 10
tasks in it (10 resets, as in P1's processes on Colab); Colab L4. *Cost (an estimate):* 30 observations x 32
inferences and 33 x 10 executed steps plus at most 150 steps x 10 tasks of rollout per policy, plus loading: under
1 h for all three.

**Code.** `measure_noise_sensitivity.py` (the episode program), `analyze_noise_sensitivity.py` (the metric, checks
that every observation has all 32 noises once from one state, the restore check, provenance, reading), `build_colab_noise_sensitivity_notebook.py`
writing `colab_noise_sensitivity.ipynb`, with tests.

**Result, run 1 (Colab L4, code `2458ae5`, 2026-12-20; `week6/xvla_third_vla/noise_sensitivity_run1/`).** All 30
observations of each policy measured (no episode ended before step 150), every restore repeated exactly, the step-0
states identical across the three policies; checks in `CHECK.txt`. Measured hand spread s after the 10 executed
steps, over 30 observations (`noise_sensitivity_report.txt`, recounted independently in `independent_recount.txt`):
X-VLA median 0.033 mm (min 0.018, max 1.13; 1 of 30 at or above 1 mm), pi0.5 median 0.97 mm (min 0.36, max 1.88;
14 of 30), SmolVLA median 1.13 mm (min 0.53, max 2.75; 19 of 30). The 32 noises disagree on the gripper at 0 of 30
observations for X-VLA, 5 for pi0.5 and 2 for SmolVLA. **Reading: in between** (X-VLA's median is under 0.1 x the
smaller reference median, but its maximum is not under 1 mm). The one X-VLA observation over 1 mm (task 0, step 50,
the next largest 0.195 mm, 28 of 30 under 0.05 mm): the 32 noises' commanded targets differ by at most 0.067 mm and
the hand paths by at most 0.05 mm over the first 6 steps; all 32 command the gripper closed from step 6, and the paths
then separate by up to 5.1 mm, so the simulator's contact amplified a difference the noise hardly made in the
commands. *(Correction, 2026-12-31: "at most 0.067 mm" does not reproduce. From `xvla/actions.jsonl`, the commanded targets of
two noises differ by up to 0.12 mm at the last step and 0.18 mm at any step (3D distance); their spread per axis at the last step is
0.023 mm. The reading is unchanged.)* Aside: pi0.5's and SmolVLA's *commanded* spreads (medians 4.2 and 5.6 mm) are 4-5 times their measured
ones, the size of the overstatement the review found in the first metric.

**Decision (the user's, 2026-12-20): X-VLA is closed for constant-noise reachability; no P1.** Under the rule this is
"in between", not "insensitive": the threshold was not changed. The reason for closing: the noise hardly changes what
X-VLA commands (29 of 30 observations under 0.2 mm, the exception driven by contact), so a noise search on X-VLA would
mainly sample the simulator's contact, not the policy's choices, and its outcome could not be read as reachability.
X-VLA, as fine-tuned for LIBERO, behaves as a nearly deterministic policy here, unlike pi0.5 and SmolVLA.

## Second VLA: pi0, the rest of the screen (DRAFT 2026-12-20; fixed at the commit its notebook is pinned to, before any episode)

*Why.* pi0's run 1 screened only 40 of P1's 153 failed states (the screen's cap, "Second VLA: pi0") and found none
resistant (4 at 0 of 8, all of which then succeeded in 24 more). The remaining 113 were never asked. This run screens
them with the same rule, so that "pi0 has no states for the question" rests on all of P1's failed states, not a
quarter. *Expectation, stated now (an estimate, not evidence):* few or no eligible states. In run 1, 0 of 40 screened
states were eligible (exact 95% upper bound 8.8%); at a true share of 3%, 113 states would give about 3.4 eligible, so
P3 (which needs 4 selected) may well not run.

**Unchanged from "Second VLA: pi0".** Checkpoint `lerobot/pi0_libero_finetuned_v044` @ `45dcc8fc…`, no rename map,
n_action_steps 10, 520 steps, Colab NVIDIA L4 only, the gated tokenizer at `35e4f46…`; every session first runs
check_step5a on task 0 and the harness (P0's 9 episodes, which must repeat P0 exactly). `sampled` screen episodes
with deep_noise_search, the scene check and its rule (SCENE_VARIES), selection of up to 8 eligible states in rounds
over the tasks, P3 (40 `repeat` and 40 `sampled` episodes per selected state, ids 90000 + 100e + j, blocks of 10), the
test (exact stratified one-sided, 0.05; at least 4 selected states, else not read) and its reading.

**What is new.** *P1 is not rerun:* the failed states come from run 1's committed P1 files
(`week6/pi0_second_vla/main_run1/p1`, sha256-checked). *Screen order:* pi0's order (P1's failed states in rounds over
the tasks, each task's lowest state first) without the cap: 153 states, of which the first 40 are exactly run 1's
screened states (checked in a test); this run screens positions 40-152 (113 states: 17 each on tasks 0, 4, 6, 7 and 8,
7 on tasks 1 and 3, 6 on task 5, 4 on tasks 2 and 9). *Ids:* pi0's formula on the position i in that order,
80000 + 40i + j (j = 0-7, then 8-31), so 81600-86111: none used before, all below P3's. *Second part:* 24 more episodes
on every state at 0 of 8, at most 40 (in screen order; run 1's cap was 20 of 40 states). Only this run's states are
eligible or selected (run 1's 40 had none eligible).

**Reported.** The screen (states at 0 of 8 and at 0 of 32) for this run and with run 1's 40 added (153 in all, exact
95% intervals); if more than 40 states are at 0 of 8, those past the cap are not asked, so the eligible counts are
given as lower bounds with the range up to all of them eligible; if P3 runs, pi0's report (per state, pooled, p, leave-one-out, coverage).

**Power.** As pi0's (`week6/pi0_second_vla/power.txt`, an estimate): with sampling at 0.4%, 8 states 0.99 at a
`repeat` rate of 5.5%, 0.77 at 3%; 4 states 0.81 and 0.34.

**Cost (an estimate).** Screen 904 episodes; run 1's 416 screen episodes averaged 436 steps, so at P0's 0.0793 s per
step per process with two at once about 4.3 h, plus about 2.5 h of loading (113 processes, 2.7 min each, two at once).
Second part: deep_noise_search runs at most 10 episodes per process, so 24 episodes are 3 loads per state; at run 1's
share (4 of 40) about 11 states, about 2.2 h; at the cap of 40, about 8.2 h. P3, if it runs, up to about 5 h with
loading. Expected about 9 h without P3 (two sessions); at most about 21 h (every episode at 520 steps, the caps
reached, P3 run). Plus about 20 min of setup, check_step5a and the harness per session (not estimated).

**Code.** `analyze_pi0_rest.py` (the committed P1, the full screen order and its last 113 positions, the second part
and selection over them, provenance through analyze_pi0_main's checks with P1 folders refused, harness and rule as
pi0's, the report), `build_colab_pi0_rest_notebook.py` writing `colab_pi0_rest.ipynb` (Google Drive
`efficient_vla_runs/pi0_rest/run1`, resumable), with tests.

**Result, run 1 (2026-12-22; Colab NVIDIA L4, code `5a41e73`, two sessions; files
`week6/pi0_second_vla/rest_run1/`, checks in its `CHECK.txt`).** Harness: P0's 9 episodes equal in both sessions.
Screen: of the 113 states, 23 failed all 8 `sampled` episodes (20.4%, exact 95% 13.4-29.0%) and 5 failed all 32
(4.4%, 1.5-10.0%); the cap of 40 was not reached, so these counts are exact. With run 1's 40: 27 of 153 at 0 of 8
(12.0-24.6%) and 5 of 153 at 0 of 32 (1.1-7.5%). All 5 eligible states (task 0 state 28; task 6 states 11, 14, 20,
27) passed the scene check and were selected, so P3 ran on 5 states. P3, `repeat` / `sampled` of 40: 0/28 0/3, 6/11
0/5, 6/14 0/0, 6/20 0/1, 6/27 0/1; pooled `repeat` 0 of 200 (exact 95% 0.0-1.8%), `sampled` 10 of 200 (2.4-9.0%);
exact stratified one-sided p = 1, every leave-one-out p = 1; states with a success: `repeat` 0, `sampled` 4.
**Reading: fails**, so constant noise is not shown to help pi0 on its hardest states. The reading is not "absent":
power was estimated only for a `sampled` rate of 0.4-1% (`power.txt`); here `sampled` succeeded on 5% of P3 episodes
on states that had failed all 32 in the screen, so even these states are not resistant to resampling. Descriptively
(no test for this direction in the protocol), `repeat` was below `sampled` on 4 of the 5 states and never succeeded.
With run 1, this closes the question for pi0 on all 153 of P1's failed states: few states fail all 32 sampled draws
(5 of 153), and on those, holding one noise for the episode did not succeed once in 200 episodes.

## Diagnostic: SmolVLA's census on pi0's rule (DRAFT 2026-12-22; fixed at the commit its notebook is pinned to, before any episode)

*Why.* The full paper's diagnostic places each VLA by the share of its failed initial states that survive 32 sampled
draws, and tests constant noise on those that do (notes `reports/Full paper outline and cross-VLA novelty check.md`,
user's decision 2026-12-22). pi0 (153 failed states, 5 at 0 of 32) and pi0.5 (15, none) were measured with pi0's rule;
SmolVLA's resistant states were found with other rules (16-32 seeds on chosen tasks, steps 1, 6, 8), so it has no point
measured the same way. This run gives SmolVLA that point and puts its resistant states through pi0's P3 unchanged, so the
constant-noise test is the same on both policies.

**Policy.** `lerobot/smolvla_libero` at `a24f1f380461b665158d52acd140152c79e8b36d` (the checkpoint of every SmolVLA
result here), its camera rename map (`observation.images.image` -> `camera1`, `image2` -> `camera2`; the programs'
default), `n_action_steps=10`, 520 steps, hard resets, Colab NVIDIA L4 only (pi0's and pi0.5's GPU; fixed-noise episodes
differ between GPU types).

**Hypothesis, stated now.** (i) *Census:* a larger share of SmolVLA's failed states is at 0 of 32 than pi0's 5 of 153
(described with exact intervals; no test, as for pi0.5). (ii) *P3:* on SmolVLA's states at 0 of 32, `repeat` succeeds
more often than `sampled` at equal episodes (pi0's test). Expected size: S2's design input, about 5.5% against under 1%.
*Expectation (an estimate, not evidence):* P1 near step 0's 72.0% (216 of 300; Kaggle T4, states 0-9, seeds 0-2,
`week6/noise_reachability_step0_kaggle/nas10_all_tasks`), so about 84 failed states; at least 4 eligible, since steps 1, 6
and 8 found states that sampling never solved on tasks 0, 4, 6 and 8.

**Unchanged from "Second VLA: pi0" and "pi0, the rest of the screen".** P1 (10 tasks x states 0-29 x one `sampled`
episode through `eval_noise_selection.py --policies base`, seed 71000 + t: the same 300 (task, state, seed) as pi0 and
pi0.5); the screen order (P1's failed states in rounds over the tasks, lowest state first) *without a cap*, as in the rest
run; screen ids 80000 + 40i + j (j = 0-7, then 8-31 for states at 0 of 8, at most 40 of them, in screen order); eligible
at 0 of 32; the scene check and its rule (SCENE_VARIES); selection of up to 8 in rounds over the tasks; P3 (40 `repeat`
and 40 `sampled` per selected state, ids 90000 + 100e + j, blocks of 10); the test (exact stratified one-sided, 0.05; at
least 4 selected states, else not read) and its reading ("passes" / "fails: not shown", never "absent").
`check_step5a.py` on task 0 every session.

**What is new.** *P1 gate:* 186 to 246 successes of 300 (62% to 82%, about 10 points around step 0's 72.0%, as pi0's gate
was around its published rate); otherwise the stack is checked first (FAIL-006). With at most 114 failed states, every
screen id is below 90000 (the i-th state's last id is 80000 + 40i + 31 <= 84551). *Harness, every session, first (stops
the run):* there is no SmolVLA episode of record on an L4, so the harness checks repeatability within the run, as pi0.5's
did: task 5 state 0, 3 `sampled` episodes through `eval_noise_selection.py --policies base` (seeds 1000-1002, P1's
program) and 3 `repeat` episodes through `deep_noise_search.py` (ids 0-2, P3's program). The first session runs each
twice (`a`, `b`; all four jobs at once with 4 processes, the L4 setting), which must agree in success and steps; every later session runs `a` only, equal
to the first session's `a`. A session that dies inside its harness has it set aside. *Parallel processes:* as many as
GPU memory and host RAM allow, at most 4 (SmolVLA is about a sixth of pi0's size; 6 GB of host RAM per process, the T4
check's figure; GPU memory per process 3,000 MiB, an estimate, not measured; on an L4 the cap of 4 binds before it does,
and a process out of GPU memory fails its job, which stops the run).

**Reported.** P1 with its exact interval, per task, and beside pi0's and pi0.5's P1 on the same 300 pairs (paired counts,
descriptive). The census: failed states, at 0 of 8 and at 0 of 32 among them (exact 95%), next to pi0's (all 153 failed
states, from the two committed pi0 reports) and pi0.5's (15). If more than 40 states are at 0 of 8, the eligible count
is given as a lower bound with the range up to all of them. If P3 runs, pi0's report (per state, pooled, p,
leave-one-out, coverage).

**Power.** As pi0's (`week6/pi0_second_vla/power.txt`, an estimate): with sampling at 0.4%, 8 states 0.99 at a
`repeat` rate of 5.5%, 0.77 at 3%; 4 states 0.81 and 0.34.

**Cost (an upper bound, an estimate).** P1 300 episodes; screen at most 114 x 8 = 912; second part at most 40 x 24 = 960;
P3 at most 640: at most 2,812 episodes. At pi0's 0.0793 s per step per process (P0 of record; SmolVLA is smaller, so
probably faster) with three at once (conservative; the notebook runs 4 on an L4) and every episode at 520 steps, at most about 10.7 h of episodes, plus loading (one
process per screened state, three per second-part state, one per P3 block; SmolVLA load time not measured) and about
20 min of setup per session. At step 0's rate (about 84 failed states, so 672 screen episodes) and with most episodes
shorter, expected well under this. Several sessions, resumed from Google Drive.

**Code.** `analyze_smolvla_census.py` (harness, P1 gate, the uncapped screen and the capped second part, provenance: one
commit, clean trees, `NVIDIA L4` only, SmolVLA at its revision with its rename map; the census beside pi0 and pi0.5;
selection, P3 and the rule through `analyze_pi0_main`), `build_colab_smolvla_census_notebook.py` writing
`colab_smolvla_census.ipynb` (Google Drive `efficient_vla_runs/smolvla_census/run1`, resumable), with tests. Episodes
run through `deep_noise_search.py`, `eval_noise_selection.py`, `check_scene.py` and `check_step5a.py` unchanged.

**Result, run 1 (2026-12-23, Colab L4, one session, 11899be; `week6/smolvla_census/run1/`).** Reading: **passes**.
P1 198/300 (66.0%, exact 95% 60.3-71.3%; gate 186-246). *Census:* of 102 failed states, 36 are at 0 of 8 and **23 at 0
of 32 (22.5%, 14.9-31.9%)**, no cap hit, against pi0's 5 of 153 (3.3%, 1.1-7.5%) and pi0.5's 0 of 15: hypothesis (i) as
expected (described, not tested). 9 of the 23 are on task 0. *P3:* on 8 selected states `repeat` **36/320** (11.2%,
8.0-15.2%) against `sampled` **3/320** (0.9%, 0.2-2.7%), exact stratified one-sided p 4.9e-9, at most 7.3e-6 with any one
state left out; `repeat` solves 7 of 8 states (not 6/8), `sampled` 1 (8/2, 3/40, so 0 of 32 does not mean never). Under
the same protocol pi0's P3 failed (rest run: 0/200 against 10/200). *Limits:* five of the 8 states had been searched with constant noise in
earlier steps; on the three that had not (1/16, 5/20, 8/2; post hoc) `repeat` is 17/120 against 3/120, p 0.000725. *Checks*
(`CHECK.txt`): all 216 result folders valid, the report reproduced identically, an independent recount agrees.

## Diagnostic: how much does the noise move pi0's hand? (DRAFT 2026-12-22; fixed at the commit its notebook is pinned to, before any measurement)

*Why.* The diagnostic's first measurement (notes `reports/Full paper outline and cross-VLA novelty check.md`) is the
hand spread across noises; run 1 of "X-VLA: how much does the noise move the actions?" measured X-VLA, pi0.5 and SmolVLA,
but not pi0, the one other VLA with a P3. This adds pi0 with the same program and observations.

**Measurement.** Exactly run 1's (`measure_noise_sensitivity.py` at this commit): tasks 0-9, init state 0, seed 71000 +
task, observations at steps 0, 50 and 150 of pi0's own rollout, 32 full noises (ids 0-31) at each, the simulator restored
to the kept state for each noise, the measured hand position after the 10 executed actions; spread s per observation in
mm. pi0: `lerobot/pi0_libero_finetuned_v044` at `45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f`, `--rename_map '{}'`,
relative control, tokenizer `google/paligemma-3b-pt-224` at `35e4f46485` (the notebook stops if lerobot's latest
revision has moved), `n_action_steps 10`, Colab NVIDIA L4. One process.

**Checks.** Run 1's (one clean commit, L4, the snapshot, control mode and rename map, settings, every observation's 32
noises from one restored state, the restore repeated exactly), and one more: pi0's step-0 states have the same hash as
run 1's on all 10 tasks (the same simulator states; steps 50 and 150 follow pi0's own rollout, so they differ). Run 1's
committed files are read sha256-checked; they are not rerun.

**Reading, stated now (on pi0's median and maximum s, against run 1's committed medians).** *Noise-sensitive:* pi0's
median s >= 0.5 x pi0.5's median (0.974 mm, run 1). *Nearly insensitive:* pi0's maximum s < 1 mm and its median < 0.1 x
the smaller of pi0.5's and SmolVLA's medians. *Otherwise:* in between. Descriptive for the paper's diagnostic: no run
depends on it. *Expectation (an estimate, not evidence):* noise-sensitive, like pi0.5 (same family, same control mode).

**Cost (an estimate).** Run 1 measured three policies in under 1 h; pi0 alone (one process, about 2.7 min to load) under
1 h, plus about 20 min of setup.

**Code.** `analyze_noise_sensitivity_pi0.py` (pi0's provenance through `analyze_noise_sensitivity.check_provenance`,
run 1's observations and summary functions, the step-0 hash check against run 1, the reading, the report beside run 1's
three policies), `build_colab_noise_sensitivity_pi0_notebook.py` writing `colab_noise_sensitivity_pi0.ipynb` (Google
Drive `efficient_vla_runs/noise_sensitivity_pi0/run1`), with tests.

**Result, run 1 (2026-12-22, Colab L4, one session, 11899be; `week6/pi0_second_vla/noise_sensitivity_run1/`).** Reading:
**noise-sensitive**, as expected, and far more than expected: pi0's median spread s is 6.78 mm (min 3.14, max 14.4; at
step 0 9.19 mm), against pi0.5's 0.974, SmolVLA's 1.13 and X-VLA's 0.0332 (run 1). On the 10 step-0 states, which are
the same simulator states as run 1's (hashes equal on 10 of 10), pi0's s is 4.6 to 9.6 times pi0.5's on every task. The
commanded spread (not read) is 34.3 mm median; the gripper disagrees across noises at 6 of 30 observations (pi0.5 5,
SmolVLA 2). The hand travels about as far per chunk under pi0 as under pi0.5 (median 39.4 against 37.5 mm, noise 0), so
the difference is not one of units or scale. *Checks* (`CHECK.txt`): log clean and "All keys loaded"; one clean
provenance record at 11899be, L4, the pinned snapshot, tokenizer and settings; no secret in the environment files; the
analysis rerun from the files gives an identical report and JSON; an independent numpy recount gives the same spreads.

## Diagnostic: does a fixed noise move the hand the same way at every observation? (protocol 2026-12-22, before any number is computed)

*Why.* Step 19 found a constant arm offset about as good as constant noise; Lee et al. (arXiv 2611.33816, read
2026-12-22, a preprint) report that a fixed noise shifts the actions of pi0, pi0.5 and GR00T in a direction that is
similar across observations. If a fixed noise's effect on the hand has a part that is the same at every observation,
holding the noise for an episode acts like holding an offset, which is the mechanism the full paper proposes (notes
`reports/Full paper outline and cross-VLA novelty check.md`). Step 19's calibration measured the size of such a shift on
SmolVLA but did not test that it exceeds what chance gives, nor on any other VLA.

**Data (no new episode).** The committed noise-sensitivity measurements: run 1 (`week6/xvla_third_vla/
noise_sensitivity_run1/`, X-VLA, pi0.5, SmolVLA; sha256-checked) and, when it is committed, pi0's (README "Diagnostic:
how much does the noise move pi0's hand?"). Per policy, 30 observations (tasks 0-9 x steps 0, 50, 150), each with the
same 32 full noises (ids 0-31), the measured hand position after each of the 10 executed actions from the restored
state.

**Statistic (per policy).** d(o, j) = the hand position of noise j after the 10th action at observation o minus the mean
over the 32 noises at o (a 3-vector, in mm). e(o, j) = d(o, j) divided by the RMS over j of |d(o, j)|, so every
observation has the same weight whatever its spread (an observation with no spread at all is left out and counted in the
report). *Persistent share* P = sum over j of |mean over o of e(o, j)|^2 divided by the mean over o of sum over j of
|e(o, j)|^2: 1 if every noise moves the hand the same way, relative to that observation's spread, at every observation;
exactly 1/O on average under the null (O observations). *Null:* the noise labels permuted independently within each
observation (10,000 permutations, seed 0); p = (1 + permutations with P >= observed) / 10,001, one-sided (a
permuted P within a relative 1e-12 of the observed one counts as a tie, so summation order cannot break a tie).
*Descriptive:* P's null mean; P on d itself (spread-weighted: an observation with a large spread dominates it, so it is
not compared across policies); the mean cosine between d(o, j) and d(o', j) over pairs of observations and noises (as
Lee et al.'s alignment, on the hand rather than on the action chunk); and, for SmolVLA, the persistent shift of the
commanded arm action (per dimension, the std over noises, ddof 1, of the mean over observations and the 10 steps of the
action minus the mean over noises; environment units) beside step 19's ACTION_STD (x 0.0403, y 0.0190, z 0.0467, rx
0.0030, ry 0.0064, rz 0.0057). The two are not like for like: step 19 used `repeat` noises (here `full`), a separate set
of fresh noises as reference (here the same 32), and one state's episode per shift with the RMS over 8 states (here one
mean over 30 observations of 10 tasks, which shrinks the shift if its direction depends on the task).

**Hypothesis and reading, stated now.** *Expected (Lee et al.):* P above the null for the flow-matching VLAs with
relative control (SmolVLA, pi0.5, and pi0 when measured); for X-VLA no expectation (its spread is about 0.03 mm). *Test:*
per policy, the permutation p. *Family:* run 1's three policies (X-VLA, pi0.5, SmolVLA), Holm over the three at 0.05;
this is the reported test and it is run once, after this protocol is committed. pi0, when its measurement is committed,
is tested alone at 0.05 (its actions.jsonl sha256 added to the code then). *Reading per policy:* "a persistent component
is shown" (adjusted p < 0.05) or "not shown". A shown component is consistent with constant noise acting as a constant
offset; it does not show that the component is what makes constant noise succeed (that would need the success of these
noise ids on resistant states, which this analysis does not have).

**What it cannot show.** One chunk from a restored state per observation, so effects that build up over an episode
(changed states, gripper timing) are not seen; observations at steps 50 and 150 are on each policy's own rollout, so
policies are compared on different states there (step 0 is shared). P depends on how many observations there are (the
null is reported beside it).

**Code.** `analyze_noise_persistence.py` (reads the committed measurements through `analyze_noise_sensitivity`, the
statistic, the permutation null, Holm, the report), with tests.

**Result (2026-12-22, run once at 11899be, local CPU, 18 s; `week6/noise_persistence/`).** A persistent component is
shown for all three policies (Holm over 3; each p = 1/10,001, the smallest possible, adjusted 0.0003). Persistent share
P (null mean 0.033 for all): X-VLA 0.610, pi0.5 0.560, SmolVLA 0.730; mean cosine across observations 0.523, 0.545,
0.716. Spread-weighted P: X-VLA 0.048, pi0.5 0.518, SmolVLA 0.622. The X-VLA result is in direction only: its spread
is tiny (RMS over noises, median 0.057 mm, against pi0.5 1.66 mm and SmolVLA 1.93 mm; `independent_recount.txt`), so a
persistent component of that size cannot move X-VLA's hand by a useful amount. SmolVLA's persistent shift of the
commanded arm action (std over noises): x 0.0103, y 0.0117, z 0.0081, rx 0.0012, ry 0.0026, rz 0.0024, 0.17 (z) to 0.62 (y) times
step 19's ACTION_STD (ratios of the rounded values); the differences named above (pooling over 10 tasks in particular) make this a size
comparison only. *Checks:* an independent numpy recount gives the same P on all three; within each capture step alone
(10 observations, null about 0.10) P is 0.47-0.84 (X-VLA), 0.42-0.84 (pi0.5), 0.64-0.92 (SmolVLA), all above the
largest of 500 null permutations of the full set (exploratory, a bug check). *Reading:* with these three policies a
fixed noise moves the hand in largely the same direction at every observation, as Lee et al. report for the actions of
pi0, pi0.5 and GR00T; this is consistent with constant noise acting as a constant offset and does not show that it is
why constant noise succeeds.

**Result, pi0 (2026-12-22, tested alone at 0.05 as stated; `persistence_report_with_pi0.txt`).** pi0's measurement
(above, sha256 now in the code): a persistent component is shown, P 0.410 (null mean 0.033), p 1/10,001; spread-weighted
P 0.363; mean cosine across observations 0.379. The run-1 lines of that report are identical to the committed report.
The independent numpy recount gives the same P; within each capture step P is 0.43-0.60 (null about 0.10). pi0's
persistent share is the lowest of the four while its spread is the largest (RMS over noises, median 11.6 mm,
`independent_recount.txt`): a larger part of a noise's effect on pi0 changes from one observation to the next
(descriptive).

## Diagnostic: does a noise's push on the hand predict its success? (DRAFT 2026-12-23; fixed at the commit its notebook is pinned to, before any measurement)

*Why.* A fixed noise moves SmolVLA's hand in a persistent direction (above, P 0.730), and a constant arm offset does as
well as constant noise (step 19). That suggests a noise succeeds *because of* its push. But pi0's noises push too (P
0.410) and constant noise was not shown to help there, so the push alone is not enough. This asks the next question on
SmolVLA: among constant noises, do those that succeed push the hand differently from those that fail?

**Outcomes (no new episode).** Step 16's map: `repeat` noises 10000-10049, each once on states 0-29 of tasks 0, 4, 6
and 7 (6,000 episodes, Kaggle T4). *These outcomes have been seen* (step 16's T1: a noise's success is shared within a
task). The pushes of these noises have never been measured, so the link tested here is unknown when this is written.
The power script below read only the number of successes per state, not which noises they were.

**Push (new measurement, no full episode).** `measure_noise_sensitivity.py`'s method with `repeat` noises 10000-10049 in
place of `full` ones: on each of the four tasks, states 3, 9, 15, 21 and 28 (none at 0 of 32 in the census; spread over
0-29), the policy's own `sampled` rollout (seed 71000 + t), observations at steps 0, 50 and 150 as far as the episode
lasts: at most 15 observations per task. From each restored observation every noise's 10 actions are executed and the
measured hand position recorded. The *push* m(t, k) of noise k on task t is the mean over the task's observations of
e(o, k) as defined in the persistence diagnostic (displacement from the mean over the 50 noises, divided by the
observation's RMS): a 3-vector.

**State sets, fixed now.** *Measured:* the five states above, left out of all outcomes. *Resistant:* the census's states
at 0 of 32 on these tasks (`week6/smolvla_census/run1`): 0/0, 0/2, 0/5, 0/6, 0/7, 0/8, 0/11, 0/18, 0/27, 4/11, 4/18,
4/26, 6/8, 6/12, 6/14, 6/20, 7/12 (17; 51 successes in 850 map episodes, 12 with at least one). *Other:* the task's
remaining states.

**Tests.** Holm over the two at 0.05; one-sided; 10,000 permutations, seed 0. The null permutes the noise ids of all
outcomes with one permutation for all four tasks, so every state's count and a noise's quality shared by states and by
tasks are kept and only the link to the push is broken. (*Amended 2026-12-23 while the tests were written, before any
measurement:* the first draft permuted each task separately. A noise pushes much the same way on every task, so that
would have treated four dependent tasks as independent and passed too often.) p = (1 + permutations at or above the
observed) / 10,001.

- *T1, the push predicts success.* Per task, q(k) = noise k's success rate on the other states; R^2 of the
  least-squares fit of q on the three components of m (with intercept); the statistic is the mean over the four tasks.
- *T2, also where sampling fails.* Per task, q(k) is predicted from the push with noise k left out of the fit (fitted on
  the other states only); for each resistant state with a success and a failure, the AUROC of that prediction for the
  state's own outcomes, minus 0.5; the statistic is the mean over those states. (Leaving a noise out biases its
  prediction slightly against it, so without a link the mean AUROC is a little under 0.5; the permutations carry the
  same bias, and their mean is reported beside it.)

**Hypothesis, stated now.** T1 passes. For T2 the direction is expected to be the same (above 0.5), but a pass is not
expected unless the push explains about half of the noises' shared quality (power below).

**Gate.** The persistent share P of the 50 `repeat` noises, computed per task over its observations (the persistence
diagnostic's statistic and null), must be shown on all four tasks (Holm over the four, 0.05). A task without a
persistent push has no predictor, and nothing is then read. Also required: at least 10 observations on every task and
every restore check exact.

**Reading.**
- *T1 and T2 pass:* a noise's push predicts its success, also on states that sampling fails.
- *T1 only:* it predicts success in general; not shown for resistant states (T2 is weakly powered, so not "absent").
- *T2 only:* reported as such; not interpreted without T1, since T2's prediction rests on T1's fit.
- *Neither:* not shown that the push predicts success. The paper then says that the persistent push exists on all four
  VLAs and that its role in success is not shown.

In no case does this show that the push *causes* success: noises are compared, not manipulated. The causal evidence
stays step 19's offset control.

**Reported, not part of the rule.** Per-task R^2 and fitted direction; leave-one-noise-out R^2; T1 on all states outside
the measured five; the split-half reliability of m over observations and of q over states (how much of q any
predictor could explain); the size |m| against q (Spearman); leave-one-noise-out R^2 with the commanded action's shift (7
dimensions) in place of the hand's; pushes in mm.

**Power (`calibration/shift_success_power.py`, the tests' own code, 200 simulations x 300 permutations at 0.025;
`week6/shift_success/power.txt`; estimates).** Two extremes: pushes and noise quality drawn separately per task, or the
same on all four; the real case lies between. With a noise effect of sd 1.0 (logit) of which the push explains 0, 0.10,
0.25 and 0.50, and a push measured with reliability 0.9: T1 0.01, 0.47, 0.99, 1.00 (separate) and 0.01, 0.30, 0.81, 0.99
(shared); T2 0.04, 0.12, 0.56, 0.91 and 0.02, 0.15, 0.45, 0.80. With sd 0.5 and shares 0.10, 0.25, 0.50: T1 0.28, 0.88,
1.00 and 0.23, 0.61, 0.98; T2 0.06, 0.15, 0.41 and 0.05, 0.14, 0.35. The simulation takes the same noise quality on
resistant and other states; if they differ, T2 has less power.

**What it cannot show.** Pushes come from single chunks at restored states, so what builds up over an episode is not
seen. The hand's position only: a noise can also act through rotation or gripper timing (the commanded-action line above
is a partial look). Four tasks, one policy. One map episode per noise and state.

**Settings and cost.** SmolVLA `a24f1f3`, its rename map, n_action_steps 10, Kaggle T4 (the map's GPU type). At most 60
observations x 50 noises = 3,000 chunks. Run 1 took about 13 minutes for 960 on an L4 with one process (log times), so
about 40 minutes there; a T4 is slower by an amount not measured (estimate: under 2 h with one process per GPU).

**Code.** `measure_noise_sensitivity.py --family repeat` (new option, default `full`; refuses a folder that holds the
other family), one process per task and state; `analyze_shift_success.py` (provenance, gate, T1, T2, report; the power
script runs its tests); `build_shift_success_notebook.py` writing `kaggle_shift_success.ipynb`; with tests.

**Result, run 1 (2026-12-23, Kaggle 2 x T4, one session, 0.8 h, 91f0b4a; `week6/shift_success/run1/`).** Reading: **T1
passes, T2 does not**: a noise's push predicts its success in general; not shown for the resistant states. *Gate:* passes
on all four tasks (15 observations each; P 0.576, 0.843, 0.825, 0.711 on tasks 0, 4, 6, 7). *T1:* mean R^2 0.372 (null
mean 0.061), p 1/10,001, Holm 0.0002; per task 0.278, 0.358, 0.493, 0.360 (leave one noise out 0.120, 0.213, 0.381,
0.210). *T2:* mean AUROC 0.522 over 12 resistant states (null mean 0.509), p 0.417; per state from 0.10 (0/5) to 1.00
(4/26), both with a single success. T2 rests on 51 successes, so this is not "absent"; but with a push that explains
this much, the power estimate gave T2 a fair chance (0.45-0.91 for a share of 0.25-0.50 at noise sd 1.0, less at sd 0.5),
if noises had the same quality on resistant states as elsewhere. So the result is also what one would see if resistant
states need other pushes than ordinary ones; this run cannot tell the two apart. *Descriptive:* larger pushes succeed
less on the other states, on every task (Spearman of size against success -0.54 to -0.65); the fitted direction differs
by task; the push is measured reliably (0.965-0.992), success less so (0.652-0.819); the commanded action's shift
predicts about as well as the hand's. *Checks* (`CHECK.txt`): the report reproduced, an independent recount from the raw
files agrees. *Correction:* the protocol expected T2's null mean a little under 0.5; it is 0.509 (why was not
examined); the test compares with the permutations, so nothing changes. The protocol's cost line said one process per
GPU; the notebook ran two.

## Diagnostic: X-VLA's base run and census (DRAFT 2026-12-26; fixed at the commit its notebook is pinned to, before any episode)

*Why.* X-VLA was closed on 2026-12-20 (the user's decision, "X-VLA: how much does the noise move the actions?"): one
chunk's noise moves its hand a median 0.033 mm, so a noise search would mostly sample simulated contact. The full paper
therefore has no success rate and no census for one of its four VLAs. This reopens X-VLA for those two measurements
only, on the other three VLAs' rule. **No constant-noise test (P3) is run, whatever the census gives**: the reason for
closing it still holds.

*What the census can show.* If the noise hardly matters over a whole episode, a failed state should stay failed under new
draws, so X-VLA would have a high share at 0 of 32 and look like the best candidate for constant noise on the census
alone, while its spread says that no noise can help. That would show why the diagnostic needs both measurements. The
opposite result counts against the first one: a one-chunk spread near zero would not mean that the noise is harmless over
an episode (small differences can grow through contact).

**Hypothesis, stated now.** Most of X-VLA's failed states are at 0 of 32. It was written after the spread of 30
observations was known and before any X-VLA episode outcome in this setup.

**Policy.** As in "Third VLA: X-VLA, P1": `lerobot/xvla-libero` at `8e6aeef01f634f5d3b5be4340328f19cc2c25a65`,
`--rename_map '{}'`, absolute control (checked in the simulator after every reset), `n_action_steps=10`, 520 steps, hard
resets, tokenizer `facebook/bart-large` at `cb48c1365b`, domain id 3, lerobot `b6ec006`, Colab NVIDIA L4 only, two
processes at once.

**P1, base run.** That section's P1 unchanged: tasks 0-9 x init states 0-29 x one `sampled` episode, seed 71000 + t (the
same 300 (task, state, seed) as the other VLAs). *Gate:* at least 243 of 300 (81.0%), else the stack is checked before
anything else (FAIL-006). *Then:* the census runs only if at least 8 states fail; with fewer the reading is "X-VLA fails
too rarely here for the question", and the run ends there. Its harness runs first in every session, unchanged.

**Census.** *First part:* every P1 failed state, no cap, in pi0's order (rounds over the tasks, lowest state first), 8
`sampled` episodes through `deep_noise_search.py`, ids 80000 + 40i + j (j = 0-7). *Second part:* 24 more (j = 8-31) on
**every** state at 0 of 8. SmolVLA's and pi0's cap of 40 is dropped because most states are expected to need this part;
neither of their runs reached it, so the counts stay comparable. The P1 episode is not one of the 32. At most 57 states
can fail under the gate, so the last id is 82271, below P3's ids.

**Slow or failed? (new, X-VLA only).** lerobot's docs run X-VLA for 800 steps. A state it solves only after step 520
fails every draw here because it is slow, not because the noise is weak. The planned count of P1 failures at the step
limit cannot show this, since a failed episode normally runs to the limit. So each P1 failed state is rerun once with
its P1 seed and `--max_steps 800`, in its own folder, before the census. A state is *slow* if this rerun succeeds after step 520. The rerun
should repeat P1's first 520 steps; on tasks 3, 8 and 9 it may not, because there the fixture's pose depends on the
episode's position in its process as well as on the seed, and a rerun is always the first episode of its process
(`week6/xvla_third_vla/fixture_position.txt`: one state per task; first against fourth episode, same seed). A
success at or before step 520 is reported as "not repeated" and is not slow. On tasks 0, 1, 2, 4, 5, 6 and 7 it stops the
analysis until it is explained. Slow states stay in the census.

**Reading, stated now (one primary test; k of the n failed states at 0 of 32; exact one-sided binomial against one half,
0.05 on each side).**
- *Most survive:* k significantly above one half (n = 27: k >= 19). The hypothesis holds.
- *Most are rescued by a new draw:* k significantly below one half (n = 27: k <= 8). The hypothesis fails. This does not say
  that the noise rescued them: on tasks 2, 3, 5, 8 and 9 a new draw also moves a fixture.
- *Otherwise:* not shown either way; the share and its interval are given.

*Slow states* count in k and n. If leaving them out would change the reading, the reading carries that as a caveat, with the
counts without them.

*The paper's Sec. 4 sentence, "no choice of noise can help" when the spread is near zero,* is judged apart from the
primary test and only on tasks 0, 1, 4, 6 and 7, where nothing but the noise changes between draws. If **any** failed state
there succeeds in any of its draws, the sentence must be withdrawn or limited to one chunk, also when most states survive.
If none does, it is not contradicted, which 32 draws per state do not prove. With no failed state there it is not tested.
This takes a rescue as the noise's because the same seed repeats an episode there; the 800-step reruns check that for
every state counted. (*Too strong; corrected in the later note at the end of this section.*)

States of one task are not independent, so the p-value is too small if the failures sit on few tasks; the counts per
task are given beside it.

**Reported beside it (descriptive).** (a) P1 with its exact interval, per task, and paired with
the other three VLAs on the same 300 pairs. (b) States at 0 of 8 and at 0 of 32 (exact 95%) beside SmolVLA's 23 of 102,
pi0's 5 of 153 and pi0.5's 0 of 15. (c) The census without the slow states. (d) The census on tasks 0, 1, 4, 6 and 7,
where nothing but the noise changes between draws, and on tasks 2, 3, 5, 8 and 9, where LIBERO also moves a fixture
(`week6/xvla_third_vla/fixture_position.txt`, all ten tasks; earlier checks of some of them:
`week6/pi0_second_vla/fixture_check.txt`, `week6/noise_reachability_step7_kaggle/fixture_check.txt`), so a rescue there need
not be the noise's. (e) Successes per
state, of 8 draws if one of the first 8 succeeded and of 32 otherwise.

**Adapter check (changed before this run; the change is disclosed).** `check_step5a.py` stopped P1 run 1 because another
`full` noise changed the chunk by 0.000586, under its 0.001. That limit is there to catch a noise that never reaches the
model. It is not needed for that on X-VLA: a fixed noise repeats bit for bit, so any difference comes from the noise, and
in the sensitivity run all 32 noises gave different commands at each of the 30 observations. The limit becomes an option,
`--min_noise_change`, default 0.001 (unchanged for the other VLAs), set to **0.0001** for X-VLA, the limit the script already
uses for jitter. *This value was chosen after seeing 0.000586*, so passing it is no evidence about sensitivity. All other
checks stay. P1 and the census run `sampled` episodes, which install no fixed noise, so one check is added for them: two
torch seeds must give different `sampled` chunks.

**Power (an estimate, `week6/xvla_third_vla/census_design.txt`; states taken as independent).** At the published 91.0%,
about 27 states fail; "most survive" is then reached with probability 0.58 if the true share is 70%, 0.93 at 80% and
above 0.99 at 90%. With only 8 failed states: 0.26, 0.50 and 0.81.

**Cost (an estimate from pi0's times; X-VLA is smaller and has not been timed).** P1 under 3 h. Then, if every state
needs all 32 draws and every episode runs to its limit: with 27 failed states 864 census episodes and 27 reruns, about
8 h with loading; with 57, about 17 h. So about 11 h in all is expected at most at the published rate, over two or more
Colab sessions resumed from Google Drive.

**Changed after the independent review of `11caf10` (2026-12-26), before any X-VLA census episode.** The run ends normally
with 1-7 failed states (the notebook stopped as failed); "most are rescued" no longer credits the noise; the rule for the
Sec. 4 sentence, which hung on that reading, is its own; the caveat for slow states; the explanation and sources of the
fixture movement. The hypothesis, the primary test, its limits, the seeds and the episodes are unchanged.

**Code.** `check_step5a.py` (the option and the added check);
`analyze_xvla_census.py` (P1 through `analyze_xvla_p1`, screen order, both parts uncapped, the 800-step reruns, provenance,
the reading and the descriptive tables); `build_colab_xvla_census_notebook.py` writing `colab_xvla_census.ipynb` (Google Drive
`efficient_vla_runs/xvla_census/run1`, resumable); tests for each. `eval_noise_selection.py` and `deep_noise_search.py`
run unchanged. One real X-VLA episode through each of them comes before the long run.

**Later note, 2026-12-26 (after the second independent review; the notebook stays pinned to `a36b4fb`; written before any
result of the run was seen).** Nothing that the run executes changes, nor the hypothesis or the primary test.
1. *Correction.* The 800-step reruns do not check for every state that the same seed repeats an episode. They only expose a
   non-repeat that turns into a success by step 520; if a rerun fails again, nothing is compared with P1. The other
   evidence is the harness (3 episodes of task 5, success and steps, every session). So a rescue on tasks 0, 1, 4, 6 or 7
   could still be a non-repeat and not the noise.
2. *Replay before the Sec. 4 sentence is touched.* For every state rescued on those tasks, its rescuing draw with the lowest
   id is run once more: the same program, settings, commit and id, on an L4, in a new process and in a folder outside the
   run's (the analysis refuses extra folders). It repeats if success and the number of steps are both the same. The
   sentence is withdrawn or limited to one chunk if at least one rescue repeats. If there are rescues and none repeats,
   this run does not decide the sentence, and the missing repeatability is reported. The report's "SEC. 4 SENTENCE:
   withdraw it" line is therefore provisional until the replays are done.
3. *Fewer than 8 failed states.* No draw is run, so the Sec. 4 sentence is not tested either; the report has no line on it.
4. *Slow states* that are rescued on those tasks count against the sentence, as "any failed state" says; they are named when
   the result is written up.

**Amendment, 2026-12-28 (decided by the user; before any census draw).** Written with P1's 300 outcomes, the 800-step
reruns of run 1 and the repeatability test below known, and no census draw run. The test shows that the same seed does not
always repeat an episode on the L4: the wrist image can differ by single pixels, and an outcome can change with it. The
hypothesis, the primary test, its limits, the census draws and their ids are unchanged. Run 1's P1 and reruns are kept.
1. *P1 counts as run.* Task 2 state 5 stays a failed state, although its seed gives both outcomes.
2. *Slow check.* A rerun that succeeds by step 520 is reported as "not repeated", is not slow, and no longer stops the
   analysis on any task.
3. *Sec. 4 sentence; replaces point 2 of the later note above.* For each state rescued on tasks 0, 1, 4, 6 or 7, its rescuing
   draw with the lowest id and its P1 seed are each run three more times: 520 steps, the census's settings, an L4, every
   replay in a new process, in a folder outside the run's. Only success is compared, not the steps. The rescue is
   *confirmed* if the draw succeeds in 3 of 3 and the P1 seed fails in 3 of 3. With at least one confirmed rescue the
   sentence is withdrawn or limited to one chunk. With rescues but none confirmed, this run does not decide it. With no
   rescue it is not contradicted, as before.
4. *What this does not exclude.* If a state succeeded with one probability p whatever the noise, a rescue would be
   confirmed by chance with probability p^3 (1-p)^3, at most 1/64 per rescued state, and more over several states. The
   number of rescues tried is reported with the result.
5. *Primary test.* A rescue there may come from the rendering as well as from the noise or a moved fixture, so "most are
   rescued by a new draw" still does not credit the noise.

6. *Harness (added 2026-12-28, after the points above and before any draw).* Its 3 episodes must equal the first session's in
   success and steps, and a rendering difference can change the steps. A later session that does not match runs the 3
   episodes once more, and the run goes on if this second try matches. A second mismatch stops the run. Both tries are
   kept and reported; a session that ends between them leaves its second try to the next one.

*Code for the amendment (2026-12-28, before any draw).* The new notebook continues run 1 in its Drive folder and refuses to start
without it. P1 and the reruns stay at `a36b4fb` and must equal the committed copies in `week6/xvla_census/run1_base/`; the draws
and replays run at the new notebook's commit. The notebook stops if a requirements file, or a Python file outside the analyses,
notebook builders, tests and the repeatability test's own two files, differs from `a36b4fb`. The replays go to `efficient_vla_runs/xvla_census/run1_replays`. They must have the draws' commit and
package versions. With run 1's 11 failed states on tasks 0, 1, 4, 6 and 7 there are at most 66 of them.

*After the independent review (2026-12-29, before any draw).* No rule changes. Every gate now refuses a results file that is
empty or cut off, has a row with another task or an impossible step count, or has no provenance beside it, and names the file.
If a session ends inside a second harness try, the next one deletes that part and runs its 3 episodes again in one process.

**Result (2026-12-29; notebook pinned to `113eed6`, one new Colab L4 session after run 1; `week6/xvla_census/`).** *Reading: most are
rescued by a new draw. The hypothesis fails.*
- *P1:* 270 of 300 (90.0%, 95% 86.0-93.2%; gate 243). All 30 failures ran to step 520.
- *Census, the primary test:* 4 of the 30 failed states are at 0 of 32 (13.3%, 95% 3.8-30.7%; p = 3.0e-5 against one half):
  1/18, 6/14, 6/20 and 9/13. No state at 0 of 8 was rescued by the 24 further draws. Beside it: SmolVLA 23 of 102, pi0 5 of
  153, pi0.5 0 of 15. The first 8 draws succeed in 144 of 240 episodes.
- *Per task (0 of 32 / failed):* 0: 0/3, 1: 1/3, 2: 0/2, 3: 0/6, 4: none failed, 5: 0/7, 6: 2/4, 7: 0/1, 8: 0/2, 9: 1/2.
- *Slow states:* 0/6 and 0/28. Without them it is 4 of 28, and the reading is the same. Eight reruns succeeded by step 520 and are
  "not repeated": 2/5, 3/2, 3/12, 3/13, 3/23, 8/3, 8/7 and 9/19. All are on tasks where a fixture moves.
- *Sec. 4 sentence: withdrawn or limited to one chunk.* On tasks 0, 1, 4, 6 and 7, where only the noise changes between draws,
  8 of the 11 failed states are rescued, and all 8 of the 8 rescues tried are confirmed: the draw succeeds in 3 of 3 replays and
  the P1 seed fails in 3 of 3 (0/6, 0/14, 0/28, 1/1, 1/26, 6/0, 6/28, 7/5). Two of them, 0/6 and 0/28, are slow states. All
  24 replays of the draws also took the original number of steps.
- *Where a fixture moves* (tasks 2, 3, 5, 8, 9), 18 of 19 failed states are rescued; that does not credit the noise.
- *Harness:* the new session equals the first in all 3 episodes; no second try.

*What it means.* X-VLA's noise moves the hand a median 0.033 mm in one chunk, and still the choice of noise decides whether some
episodes succeed. So a one-chunk spread near zero does not rule a policy out, and the census is needed whatever the spread is.
How the difference grows over an episode was not measured; growth through contact is a guess. The census does not
show that one fixed noise would raise X-VLA's success rate: no constant-noise test was run, as planned.

## Third VLA: X-VLA, does constant noise solve its resistant states? (DRAFT 2026-12-29; fixed at the commit its notebook is pinned to, before any episode)

*Why, and what changed.* The census section says that no constant-noise test (P3) follows on X-VLA, whatever the census gives,
because one chunk's noise moves its hand a median 0.033 mm. The census then showed that the noise does decide some
of X-VLA's episodes (8 of 8 rescues confirmed by replays), which removes that reason. The user decided on 2026-12-29, **after seeing the
census**, to run the test. The paper must say so.

*Known when this was written:* the census: four states at 0 of 32 (1/18, 6/14, 6/20, 9/13), all four also failing at 800 steps; P3 on
SmolVLA (passed, 36/320 against 3/320) and on pi0 (failed, 0/200 against 10/200). No X-VLA episode has run on states
30-49 or with constant noise in the simulator beyond the adapter checks and the one-chunk sensitivity run.

**Hypothesis.** On X-VLA's resistant states, a noise held for the whole episode (`repeat`) succeeds more often than fresh noise in
every chunk (`sampled`). *Expectation, stated now:* it will probably not be shown. On SmolVLA the noise's push on the hand is
large and predicts success on ordinary states; X-VLA's push is far smaller, and that the noise matters over an episode does not
mean that holding it constant helps.

**Policy.** The census's: `lerobot/xvla-libero` at `8e6aeef01f634f5d3b5be4340328f19cc2c25a65`, `--rename_map '{}'`, absolute control,
`n_action_steps=10`, 520 steps, hard resets, lerobot `b6ec006`, Colab NVIDIA L4 only, two processes at once. Package versions
must equal the census's, since four states come from there.

**Step 1, more resistant states: tasks 0-9 x init states 30-49.**
- *P1:* one `sampled` episode per state (200), seed 71000 + t as on states 0-29. *Gate:* at least 162 of 200 (81%, the census's
  share), else the stack is checked first (FAIL-006).
- *Screen:* every failed state, no cap, in rounds over the tasks, lowest state first. The i-th (i from 0) gets `sampled` ids
  81200 + 40i + j: j = 0-7, then j = 8-31 if none of the 8 succeeds. At most 38 states can fail, so the last id is 82711.
  The ids of the census (80000-81191) are not used again.
- *Resistant:* 0 of 32. Each new resistant state gets one rerun with its P1 seed and 800 steps, reported only: a slow
  state stays eligible, as both arms have the same 520 steps.

**Step 2, selection.** The census's four states and step 1's resistant states together, in rounds over the tasks, lowest state first, up
to 8 that pass `check_scene.py` (its rule: only the fixtures that LIBERO moves may move). The selection uses no
constant-noise episode. If step 1 finds none, the test runs on the census's states. Fewer than 4 selected states: no test, "not read".

**Step 3, the test (P3 of the other VLAs, unchanged).** 40 `repeat` and 40 `sampled` episodes per selected state, the same new ids in
both arms: 90000 + 100e + j (e = place in the selection, j = 0-39), episode seed 1000 + id, blocks of 10 ids per process, the
arms interleaved. Earlier episodes do not count.

**Reading (one primary test).** `repeat` above `sampled`, exact stratified by state, one-sided, 0.05.
- *Passes:* "constant noise also solves resistant states of X-VLA better than fresh noise".
- *Fails:* "not shown for X-VLA", never "absent".

The test runs once. Its size is not raised after a look at the results, and no state is added or dropped then. It is the third such
test (SmolVLA, pi0, X-VLA; pi0.5 had no resistant state). Each is read at 0.05 for its own policy, and the paper lists all three.

**Reported beside it (descriptive).** Successes per state and arm; pooled rates with exact 95% intervals; coverage (states solved by each
arm); the largest p with any one state left out; the test on tasks 0, 1, 4, 6 and 7 alone, where only the noise changes between
ids; the p-value of the opposite direction, because pi0's went that way; the census's four and the new states apart. For
step 1: P1's rate, states at 0 of 8 and 0 of 32 with exact intervals, and the slow reruns. **The census's result stays the
4 of 30 on states 0-29**, the states of the other VLAs; states 30-49 are reported apart from it.

**Harness, every session, first.** `check_step5a.py` as in the census (`--min_noise_change 0.0001`). Then 3 `sampled` episodes (task 5
state 0, seeds 1000-1002, P1's program), which must equal the census's in success and steps, and 3 `repeat` episodes (same task and
state, ids 0-2, `deep_noise_search.py`), run twice in the first session, which must agree, and compared with the first
session's later. Because the L4's rendering can change an episode, a job that does not match runs once more; a second
mismatch stops the run. Both tries are kept and reported.

*Changed on 2026-12-30, after the independent review and before any episode of this test:* the `repeat` part is judged episode by
episode. In a later session an episode passes if either try equals either of the first session's two runs; in the first
session, if its second run equals its first, or the second try equals one of the two. Before, all three episodes of one try had to
equal the first session's first run. The diagnostic below found 8 of 72 repeats different on the L4, so the old rule could have
stopped a sound run for good. Another machine or stack would change most episodes in every try and still fail. The `sampled` part keeps its rule.

**Rendering differences.** The same seed does not always repeat an episode on the L4. That needs no replays here: the test compares two
arms over many ids, and such differences meet both arms alike.

**Power (`week6/pi0_second_vla/power.txt`, an estimate; equal rates assumed, `sampled` at 0.4%).** At a `repeat` rate of 5.5%: 0.81 with 4
states, 0.96 with 6, 0.99 with 8. At 3%: 0.34, 0.59 and 0.77. If `sampled` succeeds in 1%, 6 states give 0.86 and 0.33. SmolVLA's
`repeat` rate was 11.2%. A fail with few states or a small effect says little.

**Expected number of states (an estimate).** At the census's rates (10% fail, 13% of those are resistant) step 1 adds about 3, so
about 7 in all. The census's interval for the second rate, 4% to 31%, makes it about 1 to 6.

**Cost (an estimate from the census's times on the L4: 0.086 s per step per process with two at once, about 85 s to start a
process).** Step 1 about 2.5 h, step 3 about 4 h with 7 states and every episode at 520 steps: about 6.5 h in all, and about 10 h if
P1 only just passes its gate with a third of its failures resistant. Setup adds about 25 min per session. Resumable from Google
Drive, in a new folder (`efficient_vla_runs/xvla_p3/run1`).

**What it cannot show.** Whether one fixed noise raises X-VLA's overall success rate; why a held noise helps or does not; anything about
X-VLA checkpoints other than this one. Training on the successes is not part of this protocol; it would need a pass and its own protocol.

**Code.** `analyze_xvla_p3.py` (the census's four states recomputed from its committed episodes, the harness, step 1, the selection, the
test and the tables beside it) and `build_colab_xvla_p3_notebook.py`, which writes `colab_xvla_p3.ipynb`, with tests for each. The
episode programs run unchanged: the notebook stops if they or a requirements file differ from `113eed6`, the commit of the
census's draws.

**Before the run.** The analysis with tests and a mutation check; the notebook builder with its cells run against the fake episode
program; an independent review; then the pinned notebook. The local GPU is in use, so the first real X-VLA `repeat` episodes and
scene checks are the notebook's own: the harness and the scene checks of the census's four states run before P1, and an error there
stops the run.

**Result (2026-12-31; notebook pinned to `047b8a0`, one Colab L4 session; `week6/xvla_p3/`).** *Reading: fails. Not shown for X-VLA
(not "absent").* This is the outcome the protocol expected.
- *The primary test:* `repeat` 8 of 200 (4.0%, 95% 1.7-7.7%), `sampled` 4 of 200 (2.0%, 95% 0.5-5.0%), exact stratified one-sided
  p = 0.18. Opposite direction: p = 0.94.
- *Per state (`repeat` / `sampled`, of 40):* 1/18: 7/3, 6/14: 0/0, 9/13: 0/0, 1/49: 1/1, 6/20: 0/0. Each arm solves the same 2 of 5
  states. Without 1/18 the arms are equal (1 and 1, p = 0.75).
- *Step 1:* P1 188 of 200 (94.0%, 95% 89.8-96.9%; gate 162). Of the 12 failed states, 11 succeed within the first 8 draws (59 of
  96 draws succeed) and one, 1/49, is at 0 of 32 (8.3%, 95% 0.2-38.5%); it also fails at 800 steps. This is apart from the census's 4 of 30.
- *Selection:* the census's four states and 1/49; all five passed the scene check (on 9/13 the microwave, a fixture, moved 4.6 mm).
- *Descriptive:* tasks 0, 1, 4, 6 and 7 alone: 8 against 4 of 160, p = 0.18; the census's four states: 7 against 3 of 160, p = 0.16.
- *Harness:* all episodes equal in the first try, so the change of 2026-12-30 was not used.

*What it means.* A benefit of constant noise on resistant states is shown for SmolVLA only (36 against 3 of 320); it is not shown for pi0 (0
against 10 of 200) or X-VLA. The test had five states, not the seven expected, and it could miss a small effect: at a true `repeat`
rate of 3% the estimates made beforehand (above) give a power of 0.34 with 4 states and 0.59 with 6. *(Added 2026-12-31, post hoc:*
at the 2% that `sampled` reached, the power with these 5 states is 0.21 at a `repeat` rate of 4%, the observed one, and 0.84 at 8%:
`calibration/xvla_p3_power.py`, `week6/xvla_p3/posthoc_power.txt`, computed exactly, equal rates assumed.) Two states at 0 of 32 (1/18 and 1/49) were solved by further `sampled`
draws, so "resistant" means a low success rate under fresh noise, not that no draw can succeed. The test is not
extended, as the protocol says.

## Diagnostic: does X-VLA repeat an episode on the L4? (DRAFT 2026-12-27; fixed at the commit its notebook is pinned to, before any episode)

*Why.* Run 1 of the X-VLA census stopped at its 800-step reruns, as the protocol says: task 2 state 5 failed in P1 and
succeeded at step 315 in its rerun with the same seed, on a task where the same seed gives the same scene. No census draw
was run. On a local RTX 4090 the same state succeeds at step 307 with bit-identical chunks, actions and simulator states
when it runs alone, again alone, and sixth in its process as in P1, also with two processes at once (these files are kept
outside the repo, with the archived run 1). So neither its position
nor what earlier episodes leave behind explains it there. The cause on the L4 is not known; GPU arithmetic that
does not repeat exactly is a guess.

*What it decides.* Not the census's primary test, whose draws are new episodes. It decides how to treat the slow check
(which takes a rerun to repeat P1) and the Sec. 4 rule (which takes a rescue on tasks 0, 1, 4, 6 and 7 as the noise's).

**Hypothesis, stated now.** Some repeats on the L4 differ, and the first difference is in the model's chunk, with the
simulator state, images, inputs and random state before it equal.

**Episodes.** P1's own: `sampled`, seed 71000 + t, 520 steps, run 1's policy, settings and environment, L4 only, each job one
new process. `replay_trace.py` runs them like `eval_noise_selection.py` and records sha256 values of the scene, simulator
states, images, model inputs, random state, chunks and actions. Reading them slows an episode a little and changes no
number in it.

| Jobs | Episodes | Runs per state |
|---|---|---|
| `alone_1-6`: task 2 state 5, first in its process; 1-2 with nothing beside them, 3-6 two at once | 6 | 12 for 2/5, with the next row |
| `p1order_1-6`: task 2 states 0-5 in P1's order; 1-2 with nothing beside them, 3-4 at once, 5-6 each beside task 3, P1's neighbour (there it started 95 s later, here 5 s) | 36 | 6 (2/5: 12) |
| `task3_1-2`: task 3 states 0-5, the same positions | 12 | 2 |
| `task<t>_1-2`, t = 0, 1, 4, 6, 7: states 0-5, both at once | 60 | 2 |
| `probe_1-2`: 2/5, every inference and both camera images computed 5 more times in the same process | 2 | not compared |

114 compared episodes of 42 states, so 72 repeats. *Non-repeat:* a run whose trace is not bit for bit that of the largest
group of identical runs of its state. For each one the report names the first thing that differs (scene, reset, simulation,
rendering, preprocessing, random state, model, action) and its size. If no repeat differs, the true rate over
these states is below 5.0% (exact two-sided 95%, repeats taken as independent), but for 2/5 alone, 11 repeats, only below
28.5%. The report gives both. *Labels:* "simulation" includes what is not recorded (solver warm start, controller), and
"preprocessing" the robot-state observation.

**One machine.** All jobs run on one Colab machine (host, CPU, GPU driver and library versions); the analysis refuses two,
because a difference between machines would pass for one between runs. If a resumed session gets another machine, the
notebook sets the earlier jobs aside and runs all of them again.

**Reading, stated now.**
- *Not repeatable:* at least one non-repeat, or a difference in the probes. The first differences say where it starts.
- *Repeatable within this run only:* no non-repeat, but a state's success or steps differ from run 1's (for 2/5: from both of
  its outcomes there). Then sessions or machines differ, not runs on one machine.
- *Repeatable here:* neither. Run 1's event did not come back and stays unexplained; a rate below about 5%
  over these states, or 28% for 2/5, is not excluded.

**What follows.** Whatever the reading, no census draw is run before a dated amendment to the census protocol, which the
user decides on. Proposed now, before any result: P1's outcome of 2/5 stays as it is; a rerun that succeeds by step 520 is
reported as "not repeated" on every task and no longer stops the run. If X-VLA is not repeatable, a rescue on tasks
0, 1, 4, 6 and 7 counts against the Sec. 4 sentence only if the rescuing draw succeeds in 3 of 3 replays and the P1 seed
fails in 3 of 3; otherwise the replay rule of 2026-12-26 stays.

**Cost.** About 1 to 1.5 h on a Colab L4 with the set-up (an estimate from run 1's episode times), one session.

**Code.** `replay_trace.py`, `analyze_xvla_repeat.py` (the jobs, provenance and settings checks, comparison, reading),
`build_colab_xvla_repeat_notebook.py` writing `colab_xvla_repeat.ipynb` (Google Drive `efficient_vla_runs/xvla_repeat/run1`;
the census's folder is not touched), run 1's outcomes in `week6/xvla_third_vla/repeat_reference.csv` (from
`xvla_census_results.zip`, sha256 `bd7ceeba9291be8ee11e8ba2176fa3e2699de5d080aaa9f6f08b0ab0756bdac1`, by
`repeat_reference.py`), and tests for each.

**Changed after the independent review (2026-12-27), before any episode.** The one-machine rule, the separate rate for 2/5,
and wording. The episodes, hypothesis and readings are unchanged.

**Result (2026-12-28; notebook at `cda8d9f`, one session on one L4 machine).** *Reading: not repeatable.* All 26 jobs finished.
The report is `week6/xvla_third_vla/repeat_report.txt`; the traces are in `xvla_repeat_results.zip` (sha256
`abdc4e0c6c4d7865d5cedc5272e7ab7e748befae6a2ac849a96e3952d06eb42e`, kept outside the repo). The analysis gave the same report
again on another machine, except for the image differences' sizes (the images stayed on Colab), and a separate count from
the raw arrays gave the same groups.

- 8 of 72 repeats differ (11.1%, 95% 4.9% to 20.7%). All 8 are on task 2, in states 3, 4 and 5 (8 of its 36 repeats); on
  tasks 0, 1, 3, 4, 6 and 7 none of 36 does. The differences sit in three states, so the interval, which takes repeats as
  independent, is too narrow, and 11% is no general rate. On tasks 0, 1, 4, 6 and 7 alone 0 of 30 leaves a rate up to 11.6%.
- The first difference is always in the rendering: 1 to 3 pixels of the wrist image (`image2`) by 1 of 255, with the scene,
  simulator states and all else recorded before it equal. The action changes by about 1e-6 at first, and contact can
  make that grow.
- Task 2 state 5: 7 runs fail and 5 succeed, all 5 at step 315, as in run 1's P1 and rerun. It happens alone and with a
  second process. In states 3 and 4 every run succeeds (state 3 at step 331 or 336, state 4 at 310).
- Probe: the same input gives the same chunk in 520 of 520 repeats; the same simulator state gives another image in 5 of
  520, by at most 1 of 255.
- 40 of 42 states have only run 1's outcome; the others are 2/3 (steps only) and 2/5.

*Hypothesis: half right.* Some repeats differ, but the first difference is in the image, not in the model's chunk.

*Limits.* Tasks 5, 8 and 9 and states above 5 were not run. Why the renderer varies is not known. The other VLAs' runs used
the same simulator and may have the same variation; this was not tested. The local RTX 4090 showed none in the few runs of 2/5.

*What follows.* The amendment of 2026-12-28 at the end of the census section.

## Broad distillation pilot: does training on searched successes from many layouts raise SmolVLA on unseen ones? (DRAFT 2027-01-01; fixed at the commit its notebook is pinned to, before any episode)

**Why.** Steps 10 and S4 trained constant-noise successes into the weights, and the policy then solved 37% to 43% of episodes on the
trained states. Step 13 found no overall change on unseen states: 253, 260 and 286 of 472 against the base's 253. On task 0 alone every
adapter was above the base (87 to 99 of 160 against 58; seen after the fact), on tasks 6 and 7 most were below. Those adapters were trained on
a handful of states per task. LIBERO-10 success as a whole is this project's goal, and the resistant states alone cannot move it much: in the
census 23 of 300 states were at 0 of 32, while 79 more failed once and were solved by a later draw. This pilot changes two things: the
training covers many layouts, and it covers hard ones that resampling or, failing that, constant noise can solve.

**Question.** On official initial states that no training episode used, does such an adapter succeed more often than the base, and more
often than an adapter trained on as many ordinary successes?

**Hypothesis (written before any episode).** Averaged over tasks 0, 4, 6 and 8, the adapters trained on searched successes (S) succeed at
least 5 points more often than the base on the 50 official states per task, and more often than the control (O). *What speaks against it:*
step 13 above; step 4, where cloning task 0's own successes solved 1 to 3 of 80 episodes on its systematic states; and continued training
on the demonstrations (174 against 171 of 300). It is a hope with one favourable, unplanned observation (task 0), not an expectation.

**Tasks.** 0, 4, 6 and 8: 73 of the 102 failures of the census's base run, and its lowest success rates (8, 11, 15 and 13 of 30). They
were chosen on that run; the base is run again here on new seeds, so the choice does not favour an adapter. Task 8's stove moves at
every reset, in training and in evaluation.

**Training layouts are generated, not official.** A reset without an official state draws the objects from the task's own placement
regions. On 12 new layouts per task the objects cover the same ranges as in the 50 official states, and a new layout is about as far from
its nearest official one (median of the largest object displacement 27, 25, 24 and 10 mm) as official ones are from each other (28, 23, 19
and 10 mm; `calibration/layout_check.py`, `week6/broad_pilot/layout_task*.txt`). Candidate c of a task is the
reset under seed 910000 + 1000 x task + c; a candidate within 2 mm of an official state (largest object displacement) is skipped, and layout i
is the i-th one kept. The 360 layouts per task are saved as full simulator states (`make_layouts.py`, `week6/broad_pilot/layouts/`), and the run
uses those files: on task 8 one seed did not give the same state at two points of a process, so the seeds alone would not reproduce them. One
candidate was skipped (task 8); the nearest layout left is 16.9, 11.1, 10.0 and 3.1 mm from an official state. The generator refuses
layouts whose mean, spread or range differs from the official states' in any state dimension. They also settle alike: on task 0 the cream cheese is
thrown more than 50 mm while settling in 3 of 50 official states and 1 of 120 generated ones, on task 6 a plate in 2 of 50 and 2 of 120
(`calibration/layout_settle.py`, `week6/broad_pilot/settle_task*.txt`). No official state is used in training or in any
choice before the evaluation. *Layout gate:* the base's first draws on layouts 0-59 succeed in 25% to 55% of the 240 episodes (the
census's base run: 47 of 120, 39%). Otherwise the run stops: the layouts would not stand for the official ones.

**Data.** Every episode is recorded when it is run; one success per layout is kept, the first.
- *First draws:* one `sampled` episode on each of layouts 0-59 of every task (240), shared by both arms.
- *S, searched:* each layout that failed gets up to 7 more `sampled` draws, stopping at the first success. Each still unsolved gets
  up to 24 constant noises (`repeat`), stopping at the first success. Layouts unsolved after that are dropped and counted.
- *O, ordinary:* one `sampled` episode on layouts 60, 61, ... (at most 300 layouts per task) until the arm has as many
  successful layouts as S. Like self-imitation, it sees only layouts that the base solves at the first attempt.
- *Matching:* per task, both arms keep the same number of episodes, n = min(S, O), one per layout: O the first n in layout order, S
  a shuffle seeded with the task if it has more. So the arms differ in which layouts they cover and not in the number of
  episodes; searched episodes may be longer, so the report gives each arm's environment steps. The successful
  first draws are in both arms (an estimated 94 of about 225), which makes the contrast smaller and not biased.

`repeat` is the last resort and not an arm offset because on unsearched states it solved 13 of 200 episodes and the offset 5.

**Training.** `self_filtered_bc.py --stage train` with S4's settings (LoRA r16/alpha32 on the action expert, batch 16, lr 1e-4), one
adapter for all four tasks per arm and training seed 0-2: S0-S2, O0-O2. 4,000 steps, because there are about twice as many frames as in S4
(an estimate: 225 episodes at S4's 155 frames), so each frame is seen about 1.8 times (S4: 1.9). The last checkpoint is used; none is selected.

**Evaluation.** `sampled` noise, hard resets, `n_action_steps=10`, 520 steps, the same seeds for every policy.
- *Main:* the base and the six adapters on all 50 official states of the four tasks, 2 episodes per state (seeds 95000, 95001): 400 per policy.
- *Learned or not (reported):* the base and S0-S2, one episode on each of 20 trained layouts per task that the first draw had failed,
  chosen by a seeded shuffle (seed 95100): 80 per policy. It tells "did not learn" from "learned and did not generalise".
- *Guard, only if test 1 passes:* the base and S0-S2 on the 50 official states of the other six tasks, one episode (seed 95200): 300 per policy.

**Rule.**
- *Gate:* the harness of S4 in every session, the layout gate, and at least 30 matched episodes per task and arm. Otherwise not read.
  Every session also stops at its harness if its commit, packages, checkpoint or GPUs differ from the earlier sessions'; its output is then not
  attached to the next one. Before training and before the guard, every record's settings are checked as in the final analysis.
- *Test 1, S above the base.* Per state, the mean success rate of S0-S2 minus the base's; one-sided sign-flip test over the 200 states
  at 0.05, *and* each of the three adapters is above the base in total.
- *Test 2, only if test 1 passes, S above O.* The same test between the arms; the three differences are S_i - O_i.
- *Reported, not tested:* the gain with a 95% bootstrap interval over states (within tasks); every policy per task; O against the base by test 1's
  rule; states that the base failed twice against the rest; how many layouts each search stage solved.
- *Reading.* Test 1 fails: "not shown that broad distillation raises SmolVLA on unseen states", and no ten-task run follows. Test 1
  passes and test 2 does not: "distilling successes from many layouts helps; not shown that the search matters". Both pass: "the searched successes help
  more than ordinary ones".
- *Go to ten tasks* only if test 1 passes, the gain is at least 5 points, and S is not more than 5 points below the base on the other six
  tasks. These are decisions on point estimates, not claims. If test 2 fails, the ten-task run uses the cheaper kind of data, O, provided O passes test 1's rule
  (else S), and only after the guard of the other six tasks has been run for O too.

**What a gain would be worth.** The four tasks are 4 of 10: a gain of 10 points on them is 4 points on LIBERO-10 if the other tasks stay
where they are. With 198 of 300 in the census, 10 points overall would take about 25 points on these four.

**Power** (`calibration/broad_pilot_power.py`, `week6/broad_pilot/power.txt`; a simulation with assumed effects, with the spread between states
measured on step 13's base). Without differences between adapters beyond their states, test 1 passes with probability 0.69 at a gain of 5
points, 0.97 at 8 and 0.99 at 10; with an assumed SD of 0.3 (logit) between whole adapters 0.59, 0.87 and 0.95. Test 2 finds a
difference of 5 points with 0.76 and 0.49, of 10 points with 1.00 and 0.86. With that SD a true null passes in 9% to 10% of runs, not 5%: three
adapters are few, so a pass near the limit should be replicated. A third or fourth episode per state adds little in that case (0.64 and 0.66 at 5 points).

**What it cannot show.** One checkpoint, one benchmark, one round, one amount of data. On task 8 a seed does not always give the same state, so
after a session cut a few of its episodes may be paired less exactly between policies: more noise, no bias. Official states come from the same small regions
as the training layouts, so a gain is on new positions of the same objects, not new scenes. S mixes more draws and constant noise;
the pilot does not separate them. The comparison is with SmolVLA itself: X-VLA (270 of 300) and pi0.5 (285) are far above it on this benchmark.

**Compute (estimate, Kaggle 2 x T4 at about 200 episodes per hour).**

| Stage | Episodes | Hours |
|---|---|---|
| Collection: 240 first draws, about 660 more draws, about 750 constant noises, about 360 for O | about 2,000 | about 10 |
| Training: 6 adapters x 4,000 steps at step 10's 5.17 s, two at a time | | about 17 |
| Evaluation: 2,800 main, 320 on trained layouts | 3,120 | about 16 |
| Guard, if test 1 passes | 1,200 | about 6 |

About 49 h with the guard, without installs and harness: five or six sessions, a little over one week of the 45 h quota. The
660 draws come from the census (on 30 states per task its failed states would have taken 329 draws with this stopping rule, and 44 of 73 were solved within 8).
The yield and cost of the constant noises are guesses from the census's test on eight states at 0 of 32.

**Code.** `make_layouts.py` (the layouts), `layout_search.py` (one collection stage on them; which episode comes next is `walk` in the analysis),
`analyze_broad_pilot.py` (design, gates, matching, tests), `build_broad_pilot_notebook.py` (the notebook). Training and evaluation are
`self_filtered_bc.py` with two new options, both off by default: `--mmap_dir` keeps the training images on disk, because two runs with about 225
episodes each do not fit in Kaggle's RAM, and `--lora_other_tasks 1` lets the guard run an adapter on tasks it was not trained on. Retry draws use
seeds 96000-96007 and constant noises ids 300000 + 10000 x task + 24 x layout + 0 to 23, so no two layouts share a noise.

**Version 1 (2027-01-01, commit `1002093`) stopped after 27 minutes, before any episode.** The fixed-noise check on the real model failed on task 8
in "the environment seed does not change a fixed-noise chunk". The init state does not fix the stove's pose there (step 7), and the notebook
did not pass `--scene_varies`, which reports that difference instead of requiring zero. The notebook now passes it for task 8 and runs the test
suite, 22 minutes of each session in one process, in four. Nothing else in the protocol changed. The next version starts afresh.
