# Step 20: must the arm offset persist? (Kaggle 2xT4, 2026-12-03/04)

Protocol: `noise_reachability/README.md`, step 20, fixed before the run (`d90ccfe`). Notebook
`noise_reachability/kaggle_step20_offset_persistence.ipynb` at commit `d90ccfe` (pinned by `f5efde0`),
`lerobot/smolvla_libero` at `a24f1f3804`, `n_action_steps=10`, 520 steps, lerobot 0.6.2, torch 2.11.0, mujoco 3.13.0,
robosuite 1.4.1 (the same package set as steps 18 and 19). One session, 2026-12-03 20:40 to 2026-12-04 02:47 UTC
between first and last provenance records (host `88db2f3f9b24`, 6.1 h). Source: `step20_results.zip`, sha256
`a7f4613e3d596d518b7898d2617707834e2a49a49968c9718c25aed82ee73070`, committed as `run/` without logs (as steps 12-19).
Full notebook output archived in `~/archive/efficient_vla/noise-reachability-step20/`.

Files in `run/`: `task_<t>/<condition>/state<s>_block<b>/` (rows and provenance of every block), `harness/session0/`
(the 16 harness episodes), `offset_check/session0.json` (`check_step20_offsets.py` on the Kaggle machine), the
notebook's `step20_report.txt` (+ `.json`), `step20_table.csv` and `step20_harness.json`, and `repo_commit.txt`.

**Result under the rule fixed in advance: not shown that the offset must persist.** An arm offset redrawn at every
inference is not shown to succeed less often than a constant one on step 18's eight states, and the rate-ratio
interval is too wide to say that it keeps half the constant offset's rate.

| Condition (50 ids x 8 states) | Successes | Exact 95% | Against `sampled_offset1` |
|---|---|---|---|
| `sampled_offset1` (constant) | 25/400 (6.2%) | 4.1-9.1% | gate (>= 10) passes |
| `sampled_offset1_rho0` (redrawn) | 19/400 (4.8%) | 2.9-7.3% | stratified one-sided p 0.219, fails at 0.05; ratio 0.40-1.44 |
| `sampled_offset1_rho0.5` (drifting, reported only) | 33/400 (8.2%) | 5.7-11.4% | stratified p (constant above) 0.89; ratio 0.76-2.32 |

Reading (`analyze_step20.reading`): the test fails, and the ratio's lower end (0.40) is below 0.5, so the
"keeps half" clause does not apply: **not shown that the offset must persist**. The hypothesis (a redrawn offset near
sampling's rate, about 0.6%) is not supported: the redrawn arm is at 4.8%.

Reported, not part of the rule (`step20_report.txt`):

- Pooled one-sided Fisher p (constant above redrawn): 0.219.
- Step 19 replicates: `sampled_offset1` here 25/400 (6.2%) against step 19's 55/800 (6.9%) on the same states with
  other ids, two-sided Fisher p 0.783.
- Per state, constant / redrawn / drifting, of 50 each: 0/8 2/4/4, 0/6 5/4/5, 4/26 5/4/7, 4/11 1/2/6, 6/12 1/3/3,
  6/8 3/0/4, 7/33 3/2/3, 7/47 5/0/1. With 50 episodes per state these are descriptive; no per-state test was planned.

**Reading.** Step 18 found that for the noise, persistence matters: on these states a noise redrawn at every inference
solved 1 of 160 episodes (step 18's reported conditions, other ids; context, not a test). The arm offset does not
behave that way here: redrawn at every inference, with the same per-dimension size, it still solves 19 of 400, far from
the hypothesis's 0.6%, and the drifting offset (correlation 0.5 per inference) is numerically the highest of the three.
The data are therefore closer to "added arm-action variation found by search" than to "a perturbation that must stay
correlated over the episode", but the run cannot separate the two: the protocol noted in advance that at equal rates
the "keeps half" clause is reached only about half the time at 400 episodes per arm. What the paper may say is that
persistence is shown for the noise (step 18) and not shown for the arm offset (this step).

**What it cannot show.** As step 19: one offset form (Gaussian, diagonal, matched per dimension), in effect on the
arm only, eight states chosen because constant noise works there. A redrawn offset has a smaller episode mean than a
constant one of the same per-step size; that is the comparison, not a confound. 400 episodes per arm.

**Checks.**

- Harness: all 8 states reproduced both of step 18's committed `repeat` episodes (success and steps) at offset 0; no
  state dropped. One session, so no cross-session check applies.
- Offset check on the Kaggle machine (`offset_check/session0.json`, task 0 state 8, id 34000, 40 steps, commit
  `d90ccfe` clean): all 8 checks pass; rho 1 through the inference hook gives step 19's constant-offset actions with max
  difference 0.0, one advance per inference (4 in 40 steps) at rho 1 and rho 0, and rho 0 changes the offset at every
  later inference (largest change 0.111, 0.075, 0.142).
- `analyze_step20.py --root run --out ... --table ...` on the committed folder reproduces the notebook's report, its
  JSON and the table byte for byte (also on the unzipped download); `--gate harness` reproduces `step20_harness.json`.
  scipy's `fisher_exact` gives the same pooled p (0.219) and step-19 p (0.783); the stratified exact p recomputed
  independently (convolution of per-state hypergeometrics) is 0.2191. It equals the pooled p to three digits because
  every state has 50 episodes per arm.
- Provenance: 128 records (120 blocks, 8 harness folders), one commit `d90ccfe` with a clean tree, Tesla T4 x2, one
  host. Every block's `offset_rho` matches its condition (none, 0.0, 0.5); harness records carry none.
- `tools/validate_run.py --expect n_action_steps=10 --expect max_steps=520 --expect task_id=<t> --expect
  action_offset_scale=1.0 --expect family=sampled --expect offset_rho=<rho>` passes on all 120 block folders with the
  protocol's seeds (1000 + id, ids 34000 + 200i + j); `offset_rho` must be written `0.0` for the redrawn arm, because
  the tool compares that setting as text. A wrong expected rho makes it fail. 1,200 of 1,200 episodes, no duplicates;
  every row matches its line in the job's log, every failure ran the full 520 steps, and none of the 128 logs (not
  committed) has a traceback or error.
