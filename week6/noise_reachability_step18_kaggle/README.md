# Step 18 (M1): is it the constancy of the noise, or only lower noise diversity? (Kaggle 2xT4, 2026-11-25/29)

Protocol: `noise_reachability/README.md`, step 18, fixed before the run (`5554daf`). Notebook
`noise_reachability/kaggle_step18_mechanism.ipynb` at commit `5554daf` (pinned by `dfe00bd`), `lerobot/smolvla_libero`
at `a24f1f3804`, `n_action_steps=10`, 520 steps, lerobot 0.6.2, torch 2.11.0, mujoco 3.13.0, robosuite 1.4.1. Two
sessions (first to last provenance record, harness included): 2026-11-25 09:42-20:23 UTC (host `af0d18545620`, 10.7 h)
and 2026-11-28 21:20 to 11-29 01:54 UTC (`4a1386808132`, 4.6 h). Source: the second session's `step18_results.zip`
(it holds both sessions' rows), sha256 `207ebb60ae2b83914cad471345a9ac4046dc32d55ab4b8c1893d1c78fb5a59e6`, committed
as `run/` without logs (as steps 12-16). Session 1's zip: sha256 `445e7bb7b8c36613...`.

Files in `run/`: `task_<t>/<condition>/state<s>_block<b>/` (rows and provenance of every block), `harness/session<k>/`
(the 16 harness episodes of each session), the notebook's `step18_report.txt` (+ `.json`), `step18_table.csv` and
`step18_harness.json`, and `repo_commit.txt` (one line per session).

**Result under the rule fixed in advance: persistence.** Lower-temperature sampling succeeds less than constant
noise, but a slowly drifting noise keeps at least half its rate. Lower noise diversity is ruled out as the explanation.

| Condition | Successes, pooled over 8 states | One-sided Fisher p (repeat above) | Rate ratio to `repeat`, 95% | Rule |
|---|---|---|---|---|
| `repeat` (rho 1) | 50/800 (6.2%) | | | reference; gate (>= 10) passes |
| `ar_repeat_rho0.9` | 42/800 (5.2%) | 0.226 | 0.54-1.29 | not below; keeps half |
| `scaled_sigma0.5` | 1/800 (0.1%) | 1.1e-14 | 0.00-0.12 | below; does not keep half |

Reported, not part of the rule (`step18_report.txt`):

| Condition | Successes | Against `repeat` on the same ids | Rate ratio, 95% |
|---|---|---|---|
| `ar_repeat_rho0.5` | 9/160 (5.6%) | 9/160 (5.6%) | 0.35-2.84 |
| `ar_repeat_rho0` | 1/160 (0.6%) | 9/160 | 0.00-0.80 |
| `scaled_sigma1` | 1/160 (0.6%) | 9/160 | 0.00-0.80 |
| `zero` | 0/16 | 0/16 | |

- Paired `repeat` against `ar_repeat_rho0.9` (shared ids and first noise): 41 succeed only under `repeat`, 33 only
  under rho 0.9, one-sided McNemar p 0.208; it agrees with the unpaired test.
- Success against rho on j = 0-19, where all four ran: rho 0 1/160, rho 0.5 9/160, rho 0.9 7/160, rho 1 9/160.
- `zero` fails both episodes on every state, so its two episodes agree everywhere.
- Per state, `repeat` / rho 0.9 / sigma 0.5 of 100: 0/8 8/6/0, 0/6 12/15/0, 4/26 8/5/1, 4/11 2/6/0, 6/12 8/4/0,
  6/8 2/2/0, 7/33 6/3/0, 7/47 4/1/0.

**Reading.** On these eight resistant states, the base succeeds when its noise persists across inferences, not because
the noise is less diverse. Sampling at half the temperature (sigma 0.5) solves 1 of 800 episodes against constant
noise's 50; redrawing the noise at every inference, in the `repeat` form (rho 0) or the full form (sigma 1), solves 1 of
160 each against 9. A noise whose correlation between inferences is 0.9 is not shown to be worse than a constant one and
keeps at least half its rate. So exact constancy is not needed; persistence is. Not part of the rule: rho 0.5, whose
correlation with the first noise falls below 0.1 after four inferences, also matched `repeat` (9 against 9 of 160), but
its interval (0.35-2.84) is wide. The data therefore do not say how long the noise must persist, only that redrawing
it at every inference loses most of the rate. The hypothesis (rho 0.9 under half of rho 1) is not supported; sigma 0.5
behaved as expected.

**What it cannot show.** One checkpoint and eight states chosen because constant noise works there. sigma 0.5 lowers
the temperature of the full noise, while the rho family keeps `repeat`'s form; there is no low-temperature `repeat`-form
condition. Pooled `repeat` was 6.2%, against 8.3% over the selection episodes (a shrink of about 0.75, inside the power
calculation's range).

**Checks.**

- Harness: 8 of 8 states reproduced both committed episodes (success and steps) in session 0, and all 8 again in
  session 1 with the same package set; no state dropped.
- `analyze_step18.py --root run --out ... --table ...` on the committed folder reproduces the notebook's report, its
  JSON and the table byte for byte (also on the unzipped download before copying).
- Provenance: 300 block records (296 jobs; four blocks were cut by session 1's deadline and resumed in session 2), one
  commit `5554daf` with a clean tree, Tesla T4 x2 only, one package set; every record's task, state and
  `n_action_steps` match its folder.
- `tools/validate_run.py --expect n_action_steps=10 --expect max_steps=520 --expect task_id=<t>` passes on each of the
  56 (state, condition) groups with the protocol's ids (the `seed` column is 1000 + id): every episode once, nothing
  else. 2,896 of 2,896 episodes, no duplicates; rho 0.9 ran on exactly `repeat`'s ids on every state. None of the 304
  logs (not committed) has a traceback.
- Resuming: all 2,043 rows of session 1 are unchanged in the final zip.
