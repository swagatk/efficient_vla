#!/usr/bin/env bash
# Stage 2 S2 smoke run (local RTX 4090, shared): the notebook's command forms, one short episode each, real model.
set -u
cd "$(dirname "$0")/../../.."
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH=.
PY=/home/swagat/miniconda3/envs/lerobot_env/bin/python
S=week6/stage2_s2/smoke
SEARCH="$PY -u noise_reachability/deep_noise_search.py --policy_path lerobot/smolvla_libero --n_action_steps 10 --max_steps 40"
$SEARCH --family sampled --task_id 0 --init_state 30 --noise_ids 50000 --output_dir $S/task_0/screen1/state30
$SEARCH --family repeat --task_id 0 --init_state 30 --noise_ids 56000 --output_dir $S/task_0/repeat/state30_block0
$SEARCH --family repeat --task_id 0 --init_state 30 --noise_ids 10009 --output_dir $S/task_0/ticket/state30_block0
$SEARCH --family sampled --action_offset_scale 1 --task_id 0 --init_state 30 --noise_ids 56000 --output_dir $S/task_0/offset/state30_block0
$PY -u noise_reachability/check_scene.py --policy_path lerobot/smolvla_libero --n_action_steps 10 --task_id 0 --init_state 30 --output_dir $S/task_0/scene
