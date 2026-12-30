#!/bin/bash
# One named block per manual invocation, only after separate execution consent.
set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"
if [[ "$(git branch --show-current)" != "miguel/uav-preprocessing" ]]; then
  echo "The active branch must be miguel/uav-preprocessing."
  exit 1
fi
if [[ $# -ne 1 ]] || [[ "$1" != "shadow29" && "$1" != "control43" && "$1" != "shadow43" ]]; then
  echo "Select exactly one block: shadow29, control43 or shadow43."
  exit 2
fi
if [[ ! -x .venv/bin/python ]]; then
  echo "The registered local Python is unavailable. Nothing will be installed."
  exit 1
fi
export YOLO_OFFLINE=true
export YOLO_AUTOINSTALL=false
export PYTHONUNBUFFERED=1
log_dir="outputs/local_context/yolov8_uav_orthomosaic_shadow_confirmation/logs"
mkdir -p "$log_dir"
log_path="$log_dir/${1}_$(date +%Y%m%d_%H%M%S).log"
echo "Block $1: five models, fixed epoch 30, five-hour limit."
echo "This command first checks for saved explicit authorization."
if [[ -x /usr/bin/caffeinate ]]; then
  /usr/bin/caffeinate -i .venv/bin/python -m scripts.run_yolov8_uav_orthomosaic_shadow_confirmation --execute --block "$1" 2>&1 | tee "$log_path"
else
  .venv/bin/python -m scripts.run_yolov8_uav_orthomosaic_shadow_confirmation --execute --block "$1" 2>&1 | tee "$log_path"
fi
