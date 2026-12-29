#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/dong/miniconda3/envs/xlerobot_v312/bin/python}"
export PYTHONPATH="${SCRIPT_DIR}/software/src${PYTHONPATH:+:${PYTHONPATH}}"

exec "${PYTHON_BIN}" \
  "${SCRIPT_DIR}/software/examples/8_vr_teleop_with_dataset_recording_dagger.py" \
  --policy-path /home/dong/my_ws/lerobot/outputs/train/mobile_task_pick_and_place_0918_merged2_dagger_96x128/dp_xlerobot_ac_40_exec_30_drop_00/checkpoints/090000/pretrained_model \
  --enable-mobile \
  --dataset-repo dongdong123123/rollout_xlerobot_dagger \
  --num-episodes 20 \
  --environment-reset-time-s 5 \
  --task "Pick up the red drink from the table in front of you and place it on the table to your right."
