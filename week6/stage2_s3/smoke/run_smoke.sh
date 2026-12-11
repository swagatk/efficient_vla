#!/usr/bin/env bash
# Stage 2 S3 smoke run (local RTX 4090): the notebook's command forms on the real model, full-length episodes, at most
# 3 resets per process (FAIL-004). Uncommitted tree; checks that the code runs and writes what the analysis reads.
set -u
cd "$(dirname "$0")/../../.."
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH=.
PY=/home/swagat/miniconda3/envs/lerobot_env/bin/python
S=week6/stage2_s3/smoke
SEARCH="$PY -u noise_reachability/deep_noise_search.py --policy_path lerobot/smolvla_libero --n_action_steps 10"
# replay: S2's hit 56001 on 0/33 and its matched control 56000 (analyze_stage2_s3.design()), unperturbed
$SEARCH --family repeat --task_id 0 --init_state 33 --noise_ids 56000,56001 --output_dir $S/task_0/replay/state33
# the hit and its control on one perturbed scene of scale 0.3
$SEARCH --family repeat --task_id 0 --init_state 33 --noise_ids 56000,56001 --perturb_scale 0.3 --perturb_seeds 300 \
    --output_dir $S/task_0/perturb/state33
# the scene check, every pool (37 resets, 3 per process)
for i in $(seq 1 13); do
  $PY -u noise_reachability/check_perturbed_scene.py --task_id 0 --init_state 33 --scales 0.1,0.3,1 \
      --seeds '0.1:100-111;0.3:300-311;1:1000-1011' --output_dir $S/task_0/scene --max_resets_per_process 3
  [ $? -eq 0 ] && break
done
