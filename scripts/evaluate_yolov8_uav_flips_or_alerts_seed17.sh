#!/bin/bash
# Manual, local cached-prediction evaluation; no training, inference or installs.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ ! -x .venv/bin/python ]]; then
  echo "No se encuentra .venv/bin/python. No se instalará nada automáticamente." >&2
  exit 1
fi
export PYTHONUNBUFFERED=1
exec .venv/bin/python -m scripts.evaluate_yolov8_uav_flips_or_alerts_seed17 "$@"
