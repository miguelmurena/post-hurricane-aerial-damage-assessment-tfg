#!/bin/bash
# Exactly ten classifier runs, manually launched by Miguel.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ "$(git branch --show-current)" != "miguel/uav-preprocessing" ]]; then
  echo "The active branch must be miguel/uav-preprocessing. No branch change made." >&2
  exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
  echo ".venv/bin/python is missing. Nothing will be installed automatically." >&2
  exit 1
fi
log_dir="outputs/local_context/uav_mobilenet_v3_small_seed17/logs"
mkdir -p "$log_dir"
log_path="$log_dir/terminal_$(date +%Y%m%d_%H%M%S)_$$.log"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$PWD/outputs/local_context/uav_mobilenet_v3_small_seed17/matplotlib_cache"
echo "MobileNetV3 Small: building damage classification only. R160 without augmentation and with flips."
echo "Ten 30-epoch training runs and ten evaluations, seed 17, five separate orthomosaics."
echo "No time limit. Continues until all ten training runs and evaluations finish."
echo "No partial training runs will repeat. No other model or seed will start."
echo "Keep this terminal open and the Mac plugged in with its lid open."
echo "Log: $PWD/$log_path"
if [[ -x /usr/bin/caffeinate ]]; then
  /usr/bin/caffeinate -i .venv/bin/python -m scripts.run_uav_mobilenet_v3_small_seed17 --execute 2>&1 | tee "$log_path"
else
  .venv/bin/python -m scripts.run_uav_mobilenet_v3_small_seed17 --execute 2>&1 | tee "$log_path"
fi
