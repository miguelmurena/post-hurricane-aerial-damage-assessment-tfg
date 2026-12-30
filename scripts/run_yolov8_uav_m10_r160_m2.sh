#!/bin/bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="$PROJECT_ROOT/.venv/bin/python"
LOG_FILE="$PROJECT_ROOT/M10_R160_TERMINAL_LOG.txt"
ENV_FILE="$PROJECT_ROOT/M10_R160_ENVIRONMENT.txt"
MPL_DIR="$PROJECT_ROOT/outputs/local_context/matplotlib_m10_r160"
mkdir -p "$MPL_DIR"
export MPLCONFIGDIR="$MPL_DIR"
export PYTHONUNBUFFERED=1

exec > >(tee -a "$LOG_FILE") 2>&1

make_return_package() {
  exit_status=$?
  trap - EXIT
  if [ -x "$PYTHON_BIN" ]; then
    "$PYTHON_BIN" scripts/collect_yolov8_uav_m10_r160_m2_results.py || true
  fi
  if [ "$exit_status" -eq 0 ]; then
    echo "M10_R160_EXPERIMENT_COMPLETE"
    echo "Return this file to Miguel: $PROJECT_ROOT/M10_R160_RESULTS_RETURN.zip"
  else
    echo "M10_R160_EXPERIMENT_STOPPED_WITH_ERROR"
    echo "Do not repeat a training command. Return these files:"
    echo "$PROJECT_ROOT/M10_R160_RESULTS_RETURN.zip"
    echo "$PROJECT_ROOT/M10_R160_TERMINAL_LOG.txt"
  fi
  exit "$exit_status"
}
trap make_return_package EXIT

if [ ! -x "$PYTHON_BIN" ]; then
  echo "ERROR: .venv is missing. Complete the installation steps first."
  exit 1
fi

"$PYTHON_BIN" - <<'PY' | tee "$ENV_FILE"
import importlib.metadata
import platform
import sys

from uavdamage._logging import get_logger

logger = get_logger(__name__)
expected = {
    "python": "3.13.2",
    "ultralytics": "8.4.104",
    "torch": "2.13.0",
    "torchvision": "0.28.0",
    "Pillow": "12.3.0",
    "numpy": "2.5.2",
}
observed = {
    "python": platform.python_version(),
    "ultralytics": importlib.metadata.version("ultralytics"),
    "torch": importlib.metadata.version("torch"),
    "torchvision": importlib.metadata.version("torchvision"),
    "Pillow": importlib.metadata.version("Pillow"),
    "numpy": importlib.metadata.version("numpy"),
}
logger.info("machine: %s", platform.machine())
for name, value in observed.items():
    logger.info("%s: %s", name, value)
if platform.machine() != "arm64":
    raise SystemExit("ERROR: this package is intended for an Apple Silicon Mac (arm64)")
if observed != expected:
    raise SystemExit(f"ERROR: environment mismatch: expected {expected}, observed {observed}")
if sys.executable.endswith("-intel64"):
    raise SystemExit("ERROR: Rosetta/x86 Python selected instead of native Apple Silicon Python")
logger.info("environment_status: PASS")
PY

echo "Disk space before training:"
df -h .

echo "Preflight: exact dataset, split, environment, weights and final-event seal"
"$PYTHON_BIN" scripts/run_yolov8_uav_phase11_p06_combo_m10_r160_timing.py --stage validate

echo "Timing gate: exactly one epoch, seed 17"
"$PYTHON_BIN" scripts/run_yolov8_uav_phase11_p06_combo_m10_r160_timing.py --stage timing

echo "Registering the pre-authorized scientific run only if projection is <= 240 minutes per seed"
"$PYTHON_BIN" scripts/run_yolov8_uav_phase11_p06_combo_m10_r160_scientific.py --stage approve

echo "Scientific run 1/3: seed 17, 30 epochs"
"$PYTHON_BIN" scripts/run_yolov8_uav_phase11_p06_combo_m10_r160_scientific.py --seed 17 --stage all

echo "Scientific run 2/3: seed 29, 30 epochs"
"$PYTHON_BIN" scripts/run_yolov8_uav_phase11_p06_combo_m10_r160_scientific.py --seed 29 --stage all

echo "Scientific run 3/3: seed 43, 30 epochs and frozen aggregate"
"$PYTHON_BIN" scripts/run_yolov8_uav_phase11_p06_combo_m10_r160_scientific.py --seed 43 --stage all
