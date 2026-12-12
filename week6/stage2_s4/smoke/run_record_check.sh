#!/usr/bin/env bash
# Does recording leave an offset episode unchanged? The same offset ids on 7/33 with and without --record_dir on one
# GPU; informative only for ids that succeed (a failure always ends at step 520). 3 resets per process (FAIL-004).
#   bash week6/stage2_s4/smoke/run_record_check.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH=.
PY=/home/swagat/miniconda3/envs/lerobot_env/bin/python
S=week6/stage2_s4/smoke/record_check
ids=$($PY -S -c "
import sys; sys.path.insert(0, 'noise_reachability'); import analyze_stage2_s4 as a
print(*[e[2] for e in a.candidates()['O'] if e[:2] == (7, 33) and e[3] == 1.0][:9])")
set -- $ids
while [ $# -gt 0 ]; do
  part=$(echo "${@:1:3}" | tr ' ' ','); shift $(( $# < 3 ? $# : 3 ))
  for mode in plain recorded; do
    rec=""; [ $mode = recorded ] && rec="--record_dir $S/recorded/record --frame_stride 2 --record_successes_only 1"
    bash tools/logged_run.sh "s4_reccheck_$mode" $PY -u noise_reachability/deep_noise_search.py \
      --policy_path lerobot/smolvla_libero --n_action_steps 10 --family sampled --action_offset_scale 1 --task_id 7 \
      --init_state 33 --noise_ids "$part" --output_dir $S/$mode $rec
  done
done
diff $S/plain/per_episode_sampled_offset1_state33.csv $S/recorded/per_episode_sampled_offset1_state33.csv \
  && echo "IDENTICAL rows" || { echo "ROWS DIFFER"; exit 1; }
cat $S/plain/per_episode_sampled_offset1_state33.csv
