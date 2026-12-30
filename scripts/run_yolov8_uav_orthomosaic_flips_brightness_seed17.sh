#!/bin/bash
# One manual invocation: five strict-source R160 flips plus mild brightness models, maximum five-hour window.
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
log_dir="outputs/local_context/yolov8_uav_orthomosaic_flips_brightness_seed17/logs"
mkdir -p "$log_dir"
log_path="$log_dir/terminal_$(date +%Y%m%d_%H%M%S)_$$.log"
export PYTHONUNBUFFERED=1
export YOLO_OFFLINE=true
export YOLO_AUTOINSTALL=false
echo "Five R160 + flips + brightness models, seed 17. Hold out each orthomosaic once with fixed evaluation."
echo "Five-hour limit including checks and evaluation. Some work may remain pending."
echo "Completed models are preserved. No other candidates or retries of partial runs."
echo "Keep this terminal open and the Mac plugged in with its lid open."
echo "Log: $PWD/$log_path"
if [[ -x /usr/bin/caffeinate ]]; then
  /usr/bin/caffeinate -i .venv/bin/python -m scripts.run_yolov8_uav_orthomosaic_flips_brightness_seed17 --execute 2>&1 | tee "$log_path"
else
  .venv/bin/python -m scripts.run_yolov8_uav_orthomosaic_flips_brightness_seed17 --execute 2>&1 | tee "$log_path"
fi
