#!/bin/bash
# One manual invocation: one condition block, maximum five-hour window.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ "$(git branch --show-current)" != "miguel/uav-preprocessing" ]]; then
  echo "The active branch must be miguel/uav-preprocessing. No branch change made." >&2
  exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
  echo "Local .venv missing. Nothing will be installed automatically." >&2
  exit 1
fi
log_dir="outputs/local_context/yolov8_uav_paired_seed29/logs"
mkdir -p "$log_dir"
log_path="$log_dir/terminal_$(date +%Y%m%d_%H%M%S)_$$.log"
export PYTHONUNBUFFERED=1
export YOLO_OFFLINE=true
export YOLO_AUTOINSTALL=false
echo "Seed 29: five R160 controls first, then five R160 + flips in a separate invocation."
echo "Five-hour limit including checks and evaluation. Some work may remain pending."
echo "Run one pending block. Keep completed models and do not repeat partial runs."
echo "Keep this terminal open and the Mac plugged in with its lid open."
echo "Log: $PWD/$log_path"
if [[ -x /usr/bin/caffeinate ]]; then
  /usr/bin/caffeinate -i .venv/bin/python -m scripts.run_yolov8_uav_paired_seed29 --execute 2>&1 | tee "$log_path"
else
  .venv/bin/python -m scripts.run_yolov8_uav_paired_seed29 --execute 2>&1 | tee "$log_path"
fi
