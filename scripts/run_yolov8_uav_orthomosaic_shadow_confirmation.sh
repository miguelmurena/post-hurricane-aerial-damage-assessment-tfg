#!/bin/bash
# One named block per manual invocation, only after separate execution consent.
set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"
if [[ "$(git branch --show-current)" != "miguel/uav-preprocessing" ]]; then
  echo "La rama activa debe ser miguel/uav-preprocessing."
  exit 1
fi
if [[ $# -ne 1 ]] || [[ "$1" != "shadow29" && "$1" != "control43" && "$1" != "shadow43" ]]; then
  echo "Selecciona exactamente un bloque: shadow29, control43 o shadow43."
  exit 2
fi
if [[ ! -x .venv/bin/python ]]; then
  echo "No está disponible el Python local registrado; no se instalará nada."
  exit 1
fi
export YOLO_OFFLINE=true
export YOLO_AUTOINSTALL=false
export PYTHONUNBUFFERED=1
log_dir="outputs/local_context/yolov8_uav_orthomosaic_shadow_confirmation/logs"
mkdir -p "$log_dir"
log_path="$log_dir/${1}_$(date +%Y%m%d_%H%M%S).log"
echo "Bloque $1: cinco modelos, época 30 fija; ventana máxima de cinco horas."
echo "El comando verifica primero la autorización explícita guardada."
if [[ -x /usr/bin/caffeinate ]]; then
  /usr/bin/caffeinate -i .venv/bin/python -m scripts.run_yolov8_uav_orthomosaic_shadow_confirmation --execute --block "$1" 2>&1 | tee "$log_path"
else
  .venv/bin/python -m scripts.run_yolov8_uav_orthomosaic_shadow_confirmation --execute --block "$1" 2>&1 | tee "$log_path"
fi
