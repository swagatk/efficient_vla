# Stage 2 S3, Kaggle v1: do constant-noise successes survive a perturbed scene?

Protocol: `noise_reachability/README.md`, "Stage 2 S3" (written before any episode). Kaggle notebook
`swagatk/stage2-s3-perturbed-scenes` version 1 (`noise_reachability/kaggle_stage2_s3_perturbed_scenes.ipynb` at
9932992, code at f27c38d), 2 x T4, one session (6.6 h of the 11 h budget), 2026-12-11/12.

**Result: T1 fails** (p 0.0723 at 0.05). Reading as pre-registered: *not shown that a success survives a scene
perturbation of 0.3 of the benchmark's spread better than a matched noise.*

## Files

- `run/`: the notebook's output without the job logs (no log has a traceback). `run/s3_report.txt` (+ `.json`) and
  `run/s3_table.csv` (one row per perturbed episode) were written locally by `analyze_stage2_s3.py` at 32280c3 from
  these files, because the notebook's own analysis stopped (below).
- `checks/check_s3_v1.py` / `.txt`: an independent recount written without the analysis module.
  It agrees on every count and p.

## Numbers (`run/s3_report.txt`, `checks/check_s3_v1.txt`)

- Harness: 12 of 12 step-16 episodes reproduced. Provenance: 213 records, one commit (f27c38d), clean tree.
- Replay gate: 52 of 52 pairs valid (each hit succeeds again on its exact scene, each control fails again).
- Valid scenes: 13 of the 16 states have 4 at every scale; 0/2 has none at any scale, 0/5 one at 0.1 and 1.0 and none
  at 0.3, 6/20 one at 0.1, two at 0.3 and none at 1.0.

| scale | hit | control | sign-flip p (states with scenes) |
|---|---|---|---|
| 0.1 (reading) | 60/186 (32.3%) | 20/186 (10.8%) | 0.00049 (15) |
| **0.3 (T1)** | **53/186 (28.5%)** | **26/186 (14.0%)** | **0.0723 (14)** |
| 1.0 (reading) | 53/185 (28.6%) | 39/185 (21.1%) | 0.108 (14) |
| 0.3, step-16-id pairs only (reading) | 34/134 | 20/134 | 0.082 (12) |

The analysis report prints "over 16 states" (and 14 for the reading): states with no valid scene enter the test
with d = 0, which leaves the exact p unchanged; the counts in brackets above are the states that ran.

Per state at 0.3 (hit vs control successes): 0/33 20/32 vs 3/32 (d = 17); 4/11 6/8 vs 0/8 (6); 6/8 3/8 vs 0/8 (3);
0/42 2/4 vs 0/4 (2); 0/8, 4/26 and 6/12 d = 1; 0/6 6/16 vs 6/16, 0/14 0/20 vs 0/20, 0/39, 4/18 and 6/20 d = 0;
4/2 5/24 vs 6/24 (-1); 0/49 3/28 vs 6/28 (-3).

## What it shows and what it does not

- **Hits keep about 30% of their successes** under every scale (all succeeded unperturbed), close to the hypothesis'
  "about a third". The difference from the controls is not established: at 0.3 it is in the hypothesised direction but
  rests mostly on one state (0/33), and 5 of 14 states show no difference.
- **The controls were not near 4%.** Noises that failed on the exact scene succeed on 11-21% of perturbed scenes,
  rising with the scale. The power estimate (`week6/stage2_s3/power.txt`) assumed a control rate of 4.2% constant
  across states; with the observed rates the test had less power than the 0.86-0.99 estimated, so the failure is a
  "not shown", not evidence of a knife-edge.
- **Readings (not tests):** at 0.1 the hits are clearly above their controls (p 0.0005); at 1.0 the gap narrows
  (28.6% vs 21.1%). Pattern consistent with a success that is a region whose advantage fades with the size of the
  change, but S3 does not test that.

## Scene validity: three states lose scenes because an object moves in the benchmark itself

The scene check compares each object's rest shift with its shift in the unperturbed benchmark state. In three states an
object is already moving there (benchmark rows of `run/task_*/scene/perturbed_scene_state*.jsonl`): on 0/2 the second
object moves 0.49 m in x/y and drops 0.44 m (it falls off the table), on 0/5 the same object slides 0.22 m, on 6/20 the
third object moves 0.056 m. Where a falling or sliding object ends up depends on millimetres, so even f = 0.1 changes
it by more than the 1 cm limit (on 0/2 by 0.09-0.50 m at f = 0.1). The pre-registered rule then uses the scenes a state has and
reports the shortfall, as done here. The rule cannot tell whether that object matters for the task; this is a limit of
the scene check, not a fault of the perturbation (on the other 13 states the excess is at most 0.0014 m at 0.1 and 0.3, and 0 on 12 of them).

## Why the notebook's last cell failed

All episodes ran; the final analysis stopped with `FileNotFoundError` on
`task_0/perturb/state2/perturb_repeat_f0.1_n10010_state2.csv`. With no valid scene the notebook runs no episode (as
designed), but the code writing the per-episode table read every scale's file. The statistics did not depend on it.
Fixed in 32280c3 with a test that fails without the fix; the test fixture had written empty files in that case,
unlike the notebook, which hid it.
