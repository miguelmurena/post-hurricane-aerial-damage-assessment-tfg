#!/bin/bash
# One manual invocation: one condition block, maximum five-hour window.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ "$(git branch --show-current)" != "miguel/uav-preprocessing" ]]; then
  echo "La rama activa no es miguel/uav-preprocessing. No se ha cambiado de rama." >&2
  exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
  echo "No se encuentra el entorno local .venv. No se instalará nada automáticamente." >&2
  exit 1
fi
log_dir="outputs/local_context/yolov8_uav_paired_seed29/logs"
mkdir -p "$log_dir"
log_path="$log_dir/terminal_$(date +%Y%m%d_%H%M%S)_$$.log"
export PYTHONUNBUFFERED=1
export YOLO_OFFLINE=true
export YOLO_AUTOINSTALL=false
echo "Semilla 29: primero cinco controles R160; en otra invocación, cinco R160 + flips."
echo "Límite: cinco horas incluyendo comprobaciones y evaluación; puede quedar trabajo pendiente."
echo "Ejecuta un único bloque pendiente; conserva los modelos terminados y no repite entrenamientos parciales."
echo "Deja el Mac conectado a la corriente, con la tapa y esta terminal abiertas."
echo "Registro: $PWD/$log_path"
if [[ -x /usr/bin/caffeinate ]]; then
  /usr/bin/caffeinate -i .venv/bin/python -m scripts.run_yolov8_uav_paired_seed29 --execute 2>&1 | tee "$log_path"
else
  .venv/bin/python -m scripts.run_yolov8_uav_paired_seed29 --execute 2>&1 | tee "$log_path"
fi
