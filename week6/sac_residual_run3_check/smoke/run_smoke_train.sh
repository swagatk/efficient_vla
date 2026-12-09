#!/bin/bash
# Run-3 smoke, part 2 (part 1 = run_smoke.sh collection, finalized on CPU): seeded training + resume, then the
# real-model offset equivalence check.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH=$PWD WANDB_MODE=offline OMP_NUM_THREADS=4
PY=/home/swagat/miniconda3/envs/lerobot_env/bin/python
S=week6/sac_residual_run3_check/smoke
for n in 2 3; do
  $PY -u rl_based_tuning/train_online_sac.py --task_id 6 --residual_image_size 128 --seed 0 --num_episodes $n \
      --max_steps 40 --preflight_episodes 0 --batch_size 8 --warmup_episodes 1 --checkpoint_dir $S/train \
      --resume_training --seed_replay $S/collect_full/seed_manifest.json
done
$PY -u rl_based_tuning/check_zero_residual.py --mode offset --task_id 6 --init_state 11 --seed 3600001 --steps 60 \
    --offset_id 1 --out $S/offset_check.json
