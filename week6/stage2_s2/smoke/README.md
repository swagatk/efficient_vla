# Stage 2 S2 smoke run (local RTX 4090, shared with another job, 2026-12-10)

`run_smoke.sh`: one 40-step episode for each command form the notebook runs on the real model (screen `sampled`,
`repeat`, the ticket as `repeat` with a step-16 id, the offset arm `sampled --action_offset_scale 1`) and one
`check_scene.py` on task 0 state 30. Uncommitted tree; checks that the code runs and writes the files the analysis
reads, not any rate.

- All five exited 0; each result file has the name `analyze_stage2_s2.FILE_LABEL` expects; the scene check passed.
- Every provenance record passes `analyze_stage2_s2.check_settings`, except the screen's, which recorded the smoke's
  single id (50000) instead of the protocol's eight; with the protocol's ids substituted it passes.
