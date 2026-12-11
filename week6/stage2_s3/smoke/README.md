# Stage 2 S3 smoke run (local RTX 4090, 2026-12-11)

`run_smoke.sh`, uncommitted tree, full-length episodes, at most 3 resets per process (FAIL-004). Run after the
review's design change (matched controls); the scene check was run again after the perturbation-arrived criterion
was corrected (see below).

- Replay on task 0 state 33, unperturbed: S2's hit 56001 succeeds in 258 steps (on Kaggle's T4 in S2: 248; a fixed
  noise is deterministic per GPU type, not across types); its matched control 56000 (`analyze_stage2_s3.design()`)
  fails (520 steps). A valid pair.
- The pair on perturbed scene 300 of scale 0.3: hit success (308 steps), control failure.
- `check_perturbed_scene.py` on 0/33, all pools (benchmark + 36 resets in 13 processes): every perturbation reached the
  simulator (the scene moved from the benchmark reset by at least 0.99 of the injected offset); every scene of 0.1
  and 0.3 valid; at 1.0 seeds 1004 (0.21 m) and 1007 (0.16 m) invalid.
- A first run of the scene check stopped at 1.0 seed 1004: the arrival test then required the move to match the
  injected offset, and an object pushed out of an overlap during the settling steps broke that. The test now only
  requires the scene to have moved (a perturbation that never arrives leaves it equal to the benchmark reset); the
  pushed scene is refused by the validity check, as intended.
- `analyze_stage2_s3.scene_seeds` on this folder: 0.1 100-103, 0.3 300-303, 1.0 1000-1003.
- Provenance: the replay record fails `check_settings` only on its ids (the smoke ran one of the state's 8 pairs) and
  passes with the state's 16 ids; the perturbed record fails on its seeds (one instead of the first four valid). These
  check the code paths and file names, not any rate.
