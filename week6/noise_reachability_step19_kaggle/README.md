# Step 19: does a constant *action* offset, found by search, reach the same states? (Kaggle 2xT4, 2026-12-02)

Protocol: `noise_reachability/README.md`, step 19, fixed before the run (`ec3456c`). Notebook
`noise_reachability/kaggle_step19_action_offset.ipynb` at commit `ec3456c` (pinned by `8e89a5b`), `lerobot/smolvla_libero`
at `a24f1f3804`, `n_action_steps=10`, 520 steps, lerobot 0.6.2, torch 2.11.0, mujoco 3.13.0, robosuite 1.4.1 (the same
package set as step 18). One session, 2026-12-02 11:13-20:11 UTC between first and last provenance records (host
`06ae605dce3f`, 9.0 h). Source: `step19_results.zip`, sha256
`7f2c2afecb9636423e517a3480e04b712bd21aee08326c40846e61fcf78be342`, committed as `run/` without logs (as steps 12-18).

Files in `run/`: `task_<t>/<condition>/state<s>_block<b>/` (rows and provenance of every block), `harness/session0/`
(the 16 harness episodes), the notebook's `step19_report.txt` (+ `.json`), `step19_table.csv` and `step19_harness.json`,
and `repo_commit.txt`.

**Result under the rule fixed in advance: not noise-specific.** A constant offset on the executed actions, of matched
size and found by search over 100 ids per state, reaches step 18's eight resistant states about as often as a constant
noise does. Neither scale is shown below constant noise, and the matched scale keeps at least half its rate.

| Condition | Successes, pooled over 8 states | One-sided Fisher p (repeat above) | Rate ratio to `repeat`, 95% | Rule |
|---|---|---|---|---|
| `repeat` (step 18, committed) | 50/800 (6.2%) | | | reference; gate (>= 10) passes |
| `sampled_offset1` (matched) | 55/800 (6.9%) | 0.728 | 0.74-1.65 | not below; keeps half |
| `sampled_offset2` (twice) | 35/800 (4.4%) | 0.0591 | 0.44-1.10 | not below; does not keep half |

Holm over the two tests at 0.05: the smaller p (0.0591) is above 0.025, so neither scale is below. Reading
(`analyze_step19.overall_reading`): "either scale keeps half and is not below" -> **not noise-specific**.

Reported, not part of the rule (`step19_report.txt`):

- Per state, `repeat` (step 18) / offset 1 / offset 2, of 100 each: 0/8 8/7/5, 0/6 12/10/7, 4/26 8/1/1, 4/11 2/7/5,
  6/12 8/7/4, 6/8 2/8/5, 7/33 6/12/4, 7/47 4/3/4. With 100 episodes per state these differences are descriptive; no
  per-state test was planned.
- Scale 2 against scale 1 on the same ids (same offset direction, twice the size): 49 succeed only at scale 1, 29 only
  at scale 2, two-sided McNemar p 0.031. The larger offset does not help and may hurt.

**Reading.** On these eight states, a search over constant arm offsets of the size a constant noise induces finds
successes as often as a search over constant noises. The referee's objection holds: the evidence that the base can be
steered into these states by something held fixed for the episode does not show that the *noise* is the necessary
channel. The paper's claim narrows to "a persistent perturbation found by search", and its Discussion must say so. The
hypothesis (offset under half of `repeat`'s rate) is not supported at either scale.

For context only (step 18's reported conditions, other ids and other episodes, not a test): redrawing the noise at
every inference solved 1 of 160 episodes on these states in both forms (`ar_repeat_rho0`, `scaled_sigma1`). The offset
conditions run the base with ordinary sampled noise, so what lifts them well above that is the constant offset.

**What it cannot show.** One offset form (constant, Gaussian, diagonal, matched per dimension), two sizes, eight states
chosen because constant noise works there. The offset is in effect arm-only: the Panda gripper reads only the sign of
its action and the base's gripper actions sit near +-1, so the gripper part never changes what the gripper does. The
result therefore says that a constant arm offset substitutes for the noise on these states; it does not say whether
the noise also acts through gripper timing. The reference ran in an earlier session (step 18) on the same stack; the
harness, not a concurrent arm, establishes that the stack is the same.

**Checks.**

- Harness: all 8 states reproduced both of step 18's committed `repeat` episodes (success and steps) with the new code
  path at offset 0; no state dropped. One session, so no cross-session check applies.
- `analyze_step19.py --root run --out ... --table ...` on the committed folder reproduces the notebook's report, its
  JSON and the table byte for byte (also on the unzipped download before copying); `--gate harness` reproduces
  `step19_harness.json`. scipy's `fisher_exact` and `binomtest` give the same p-values (0.728, 0.0591, McNemar 0.0308).
- Provenance: 168 records (160 blocks, 8 harness folders), one commit `ec3456c` with a clean tree
  (`git_dirty` and `git_dirty_noise_reachability` false), Tesla T4 x2, one package set. Every block's task, state,
  ids, family `sampled`, `action_offset_scale` (1.0 or 2.0), `n_action_steps` 10 and `max_steps` 520 match its
  folder; every harness record is `repeat` at offset 0. The `action_offset_std` in every record equals
  `week6/noise_reachability_step19/calibration/offset_scale.json` (rounded to 6 digits).
- `tools/validate_run.py --expect n_action_steps=10 --expect max_steps=520 --expect task_id=<t> --expect
  action_offset_scale=<c> --expect family=sampled` passes on all 160 block folders with the protocol's ids (the `seed`
  column is 1000 + id); a wrong expected scale makes it fail. 1,600 of 1,600 episodes, no duplicates; every row
  matches its line in the job's log, and every failure ran the full 520 steps. None of the 168 logs (not committed)
  has a traceback or error.
