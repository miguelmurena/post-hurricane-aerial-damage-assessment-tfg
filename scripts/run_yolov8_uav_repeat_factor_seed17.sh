#!/bin/bash
# Single terminal entry point: preflight, five sequential runs, fixed evaluation.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ ! -x .venv/bin/python ]]; then
  echo "Local .venv missing. Nothing will be installed automatically." >&2
  exit 1
fi
log_dir="outputs/local_context/yolov8_uav_repeat_factor_seed17/logs"
mkdir -p "$log_dir"
log_path="$log_dir/terminal_$(date +%Y%m%d_%H%M%S)_$$.log"
export PYTHONUNBUFFERED=1
export YOLO_OFFLINE=true
export YOLO_AUTOINSTALL=false
echo "Five consecutive training runs followed by evaluation."
echo "Estimated training time: about 4 hours 30 minutes, plus checks and evaluation."
echo "Keep this terminal open and the Mac plugged in with its lid open."
echo "Log: $PWD/$log_path"
if [[ -x /usr/bin/caffeinate ]]; then
  /usr/bin/caffeinate -i .venv/bin/python -m scripts.run_yolov8_uav_repeat_factor_seed17 --execute 2>&1 | tee "$log_path"
else
  .venv/bin/python -m scripts.run_yolov8_uav_repeat_factor_seed17 --execute 2>&1 | tee "$log_path"
fi
