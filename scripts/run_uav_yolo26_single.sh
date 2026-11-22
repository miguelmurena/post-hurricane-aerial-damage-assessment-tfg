#!/bin/bash
set -euo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
if [[ "$(git branch --show-current)" != "miguel/uav-preprocessing" ]]; then
  echo "Rama incorrecta. Detente y comparte este mensaje; no cambies de rama."
  exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
  echo "Falta el Python local. Detente y comparte este mensaje."
  exit 1
fi
export PYTHONUNBUFFERED=1
export YOLO_OFFLINE=true
export YOLO_AUTOINSTALL=false
export YOLO_CONFIG_DIR="$TASK_ROOT/outputs/local_context/uav_yolo26_single_kennedy_seed17/ultralytics_settings"
export MPLCONFIGDIR="$TASK_ROOT/outputs/local_context/uav_yolo26_single_kennedy_seed17/matplotlib"
mkdir -p "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"
if [[ "$(uname -s)" == Darwin ]] && command -v caffeinate >/dev/null; then
  exec caffeinate -i .venv/bin/python -m scripts.run_uav_yolo26_single "$@"
else
  exec .venv/bin/python -m scripts.run_uav_yolo26_single "$@"
fi
