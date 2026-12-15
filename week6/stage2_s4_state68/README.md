# Stage 2 S4 follow-up: where O and N fail on 6/8 (Kaggle, 2 x T4)

Protocol and rule: `noise_reachability/README.md`, "Stage 2 S4 follow-up" (fixed 2026-12-14, before any episode of this
run). Explains S4's O-N difference on task 6, state 8; adds no new evidence on O against N (same adapters, same episodes,
one state). Counts only, no test.

## Run

- Kernel `swagatk/stage2-s4-state68-grasp` version 1 (`kaggle/kernel-metadata_v1.json`), notebook
  `noise_reachability/kaggle_s4_state68.ipynb` at `cbadbc7`, input: output of `stage2-s4-offset-distillation` version 2
  (the six adapters, sha256 checked). One session, 2026-12-15; Tesla T4 x 2.
- Files: `kaggle/run_v1/` (report, per-episode rows, provenance, logs, harness). The step logs (`.npz`, 12 MB with the
  rest) are in the local archive only: `~/archive/efficient_vla/stage2-s4-state68-v1` (SHA256SUMS inside).

## Checks

- Gate: step 16's harness reproduced in the session; 192 of 192 episodes have S4's exact success and step count
  (needs 176).
- `tools/validate_run.py` on each of the 24 parts (task 6, state 8, its 8 seeds): every check passed.
- Independent recount (`kaggle/independent_recount.py`, written from the rule's text, shares no code with
  `analyze_s4_state68.py`): the same counts in every cell, and 192 of 192 reproduced against S4's committed rows.
- `analyze_s4_state68.py` rerun locally on the downloaded files: identical report.
- The log's one traceback (about 100 s) is MuJoCo's EGL context destructor at interpreter exit, after "EGL context ok".

## Result (`kaggle/run_v1/s4_state68_report.txt`, `kaggle/derived_counts.txt`)

| 96 episodes per arm, 3 adapters each | O | N |
|---|---|---|
| success | 50 | 7 |
| first grasp missed | 57 | 86 |
| failures after a missed first grasp | 41 of 46 | 79 of 89 |
| after a miss: mug lifted later | 56 of 57 | 50 of 86 |
| after a miss: success | 16 of 57 | 7 of 86 |
| first grasp held: success | 34 of 39 | 0 of 10 |
| furthest stage: never lifted | 1 | 36 |
| lifted, not on plate | 26 | 45 |
| mug placed, pudding not | 19 | 8 |

Per adapter: O0 17, O1 19, O2 14; N0 2, N1 1, N2 4 successes of 32 (first grasp missed: O 19, 18, 20; N 29, 28, 29).

**Reading (the rule's):** the hypothesis holds: most of N's failures follow a missed first grasp (79 of 89), and N misses
more often than O (86 against 57 of 96).

**Beyond the rule (descriptive, after seeing the counts):**
- A missed first grasp is the usual route to failure in both arms: O's failures follow one too (41 of 46). On the T4s O
  misses in 57 of 96, where the local RTX 4090 had 1 of 24, so the laptop diagnostic overstated the difference in miss
  rates.
- What separates the arms is also recovery: after a miss O lifts the mug later in 56 of 57, N in 50 of 86; N never lifts
  it in 36 episodes, O in 1.
- N's 10 episodes with a held first grasp all failed (O: 34 of 39 succeeded). Ten episodes; not read further.

**What it cannot show.** That N learned the miss (or the poor recovery) from its training episodes: the base is not run
and nothing is retrained. Nothing beyond 6/8. Six adapters on one state, so no test.
