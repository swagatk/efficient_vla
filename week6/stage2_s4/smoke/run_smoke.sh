#!/usr/bin/env bash
# Stage 2 S4 smoke run (local GPU, real entry points, full-length episodes): record an offset success and noise
# successes, check that recording does not change an offset episode, train a 20-step multi-task adapter on tasks 0 and
# 7, evaluate it and the base for one episode each. At most 3 resets per process (FAIL-004).
#   bash week6/stage2_s4/smoke/run_smoke.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=/home/swagat/miniconda3/envs/lerobot_env/bin/python
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH=.
S=week6/stage2_s4/smoke
P=lerobot/smolvla_libero
R="bash tools/logged_run.sh"
SEARCH="$PY -u noise_reachability/deep_noise_search.py --policy_path $P --n_action_steps 10"
rm -rf $S/replay $S/plain $S/train_data $S/runs $S/eval
# 1. an offset episode (step 19's success 31201 on 7/33, scale 1), recorded, and the same episode not recorded
$R s4_smoke_O $SEARCH --family sampled --action_offset_scale 1 --task_id 7 --init_state 33 --noise_ids 31201 \
  --output_dir $S/replay/O/task_7/state33_offset1 --record_dir $S/replay/O/task_7/state33_offset1/record \
  --frame_stride 2 --record_successes_only 0
$R s4_smoke_O_plain $SEARCH --family sampled --action_offset_scale 1 --task_id 7 --init_state 33 --noise_ids 31201 \
  --output_dir $S/plain
# 2. noise episodes (step 8's 1459 on 7/33, step 18's 10009 on 0/6), recorded
$R s4_smoke_N7 $SEARCH --family repeat --task_id 7 --init_state 33 --noise_ids 1459 \
  --output_dir $S/replay/N/task_7/state33 --record_dir $S/replay/N/task_7/state33/record --frame_stride 2 \
  --record_successes_only 0
$R s4_smoke_N0 $SEARCH --family repeat --task_id 0 --init_state 6 --noise_ids 10009 \
  --output_dir $S/replay/N/task_0/state6 --record_dir $S/replay/N/task_0/state6/record --frame_stride 2 \
  --record_successes_only 0
# 3. a multi-task training folder (task prefix as the notebook) and 20 training steps; --selection all only here, so
#    the smoke trains even if a replay fails on this GPU
mkdir -p $S/train_data/mixed/episodes
for f in $S/replay/O/task_7/state33_offset1/record/episodes/*.npz; do cp "$f" "$S/train_data/mixed/episodes/t7_$(basename "$f")"; done
for f in $S/replay/N/task_0/state6/record/episodes/*.npz; do cp "$f" "$S/train_data/mixed/episodes/t0_$(basename "$f")"; done
SFBC="$PY -u self_filtered_bc/self_filtered_bc.py --n_action_steps 10 --policy_path $P"
$R s4_smoke_train $SFBC --task_id 0 --stage train --task_ids 0,7 --seed 0 --selection all --train_steps 20 \
  --batch_size 4 --log_every 5 --val_every 1000 --data_dir $S/train_data/mixed --output_dir $S/runs/mixed
# 4. one evaluation episode each: the adapter on tasks 7 and 0, the base on task 7
$R s4_smoke_eval7 $SFBC --task_id 7 --stage eval --eval_policies lora --lora_dir $S/runs/mixed/adapter \
  --output_dir $S/runs/mixed --eval_init_states 33 --eval_seeds 16 --eval_output_dir $S/eval/mixed/task_7/part0
$R s4_smoke_eval0 $SFBC --task_id 0 --stage eval --eval_policies lora --lora_dir $S/runs/mixed/adapter \
  --output_dir $S/runs/mixed --eval_init_states 6 --eval_seeds 16 --eval_output_dir $S/eval/mixed/task_0/part0
$R s4_smoke_base $SFBC --task_id 7 --stage eval --eval_policies base --eval_init_states 33 --eval_seeds 16 \
  --eval_output_dir $S/eval/base/task_7/part0
# 5. an adapter trained on tasks 0 and 7 must be refused on task 4
if $SFBC --task_id 4 --stage eval --eval_policies lora --lora_dir $S/runs/mixed/adapter --output_dir $S/runs/mixed \
     --eval_init_states 11 --eval_seeds 16 --eval_output_dir $S/eval/refused 2> $S/refused.txt; then
  echo "SMOKE FAIL: task 4 accepted"; exit 1
fi
grep -q "trained on tasks \[0, 7\]" $S/refused.txt && echo "task 4 refused as expected"
echo SMOKE DONE
