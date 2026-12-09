#!/bin/bash
# Run-3 smoke on the local GPU (real SmolVLA, LIBERO task 6): collection, finalize, seeded training + resume.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH=$PWD WANDB_MODE=offline OMP_NUM_THREADS=4
PY=/home/swagat/miniconda3/envs/lerobot_env/bin/python
T=rl_based_tuning/train_online_sac.py
S=week6/sac_residual_run3_check/smoke
COMMON="--task_id 6 --residual_image_size 128"
# 1. Short episodes: base fails at 60 steps, so the state qualifies and one offset episode runs.
$PY -u $T $COMMON --collect_seeds --collect_states 10 --collect_base_episodes 1 --collect_offset_ids 1 \
    --max_steps 60 --checkpoint_dir $S/collect_short
# 2. Full length, no base phase (every state qualifies), 2 offsets on 2 states: real successes to store.
$PY -u $T $COMMON --collect_seeds --collect_states 11-12 --collect_base_episodes 0 --collect_offset_ids 2 \
    --checkpoint_dir $S/collect_full/shard_0
$PY -u $T $COMMON --collect_finalize --collect_base_episodes 0 --collect_offset_ids 2 --seed_min_episodes 1 \
    --seed_min_states 1 --checkpoint_dir $S/collect_full
# 3. Seeded training, 2 short episodes, then a resumed session to 3.
for n in 2 3; do
  $PY -u $T $COMMON --seed 0 --num_episodes $n --max_steps 40 --preflight_episodes 0 --batch_size 8 \
      --warmup_episodes 1 --checkpoint_dir $S/train --resume_training --seed_replay $S/collect_full/seed_manifest.json
done
