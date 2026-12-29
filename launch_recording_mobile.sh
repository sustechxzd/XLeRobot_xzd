#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "$0")"
if [[ ${1:-} == --web ]]; then
    shift
    exec python software/recording_web/server.py "$@"
fi
exec python software/examples/8_vr_teleop_with_dataset_recording_mobile.py --head-camera-mode rgb "$@"
