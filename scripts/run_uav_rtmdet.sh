#!/bin/bash
set -euo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
if [[ "$(git branch --show-current)" != "miguel/uav-preprocessing" ]]; then
  echo "STOPPED: wrong branch. Do not switch branches without authorization."
  exit 1
fi
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$TASK_ROOT/outputs/local_context/uav_rtmdet_five_orthomosaics_seed17/matplotlib"
export XDG_CACHE_HOME="$TASK_ROOT/outputs/local_context/uav_rtmdet_five_orthomosaics_seed17/cache"
TASK_PYTHON="$TASK_ROOT/outputs/local_context/uav_rtmdet_five_orthomosaics_seed17/environment/venv/bin/python"
if [[ ! -x "$TASK_PYTHON" ]]; then
  echo "STOPPED: the isolated RTMDet environment is missing."
  exit 1
fi
if [[ $# -eq 0 ]]; then
  set -- all
fi
if [[ "$(uname -s)" == Darwin ]] && command -v caffeinate >/dev/null; then
  exec caffeinate -i "$TASK_PYTHON" -m scripts.run_uav_rtmdet "$@"
else
  exec "$TASK_PYTHON" -m scripts.run_uav_rtmdet "$@"
fi
