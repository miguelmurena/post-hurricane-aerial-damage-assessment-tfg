#!/bin/bash
set -euo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
if [[ "$(git branch --show-current)" != "miguel/uav-preprocessing" ]]; then
  echo "Rama incorrecta. Conserva el mensaje; no cambies de rama."
  exit 1
fi
export PYTHONUNBUFFERED=1 YOLO_OFFLINE=true YOLO_AUTOINSTALL=false HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export YOLO_CONFIG_DIR="$TASK_ROOT/outputs/local_context/uav_hybrid_nested_orthomosaics_seed17/ultralytics_settings"
export MPLCONFIGDIR="$TASK_ROOT/outputs/local_context/uav_hybrid_nested_orthomosaics_seed17/matplotlib"
mkdir -p "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"
if [[ "$(uname -s)" == Darwin ]] && command -v caffeinate >/dev/null; then
  exec caffeinate -i .venv/bin/python -m scripts.run_uav_hybrid_nested_orthomosaics "${@:-all}"
else
  exec .venv/bin/python -m scripts.run_uav_hybrid_nested_orthomosaics "${@:-all}"
fi
