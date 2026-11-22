#!/bin/bash
set -euo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
if [[ ! -x .venv/bin/python ]]; then
  echo "Falta el Python local. Detente y comparte este mensaje."
  exit 1
fi
export PYTHONUNBUFFERED=1
export YOLO_AUTOINSTALL=false
export YOLO_OFFLINE=true
export YOLO_CONFIG_DIR="$TASK_ROOT/outputs/local_context/uav_native_instance_screen_seed17/ultralytics_settings"
if [[ "$(git branch --show-current)" != "miguel/uav-preprocessing" ]]; then
  echo "Rama incorrecta. Detente; no cambies de rama sin autorización de Miguel."
  exit 1
fi
mkdir -p "$YOLO_CONFIG_DIR"
if [[ "$(uname -s)" == Darwin ]] && command -v caffeinate >/dev/null; then
  exec caffeinate -i .venv/bin/python -m scripts.run_uav_native_instance_screen "$@"
else
  exec .venv/bin/python -m scripts.run_uav_native_instance_screen "$@"
fi
