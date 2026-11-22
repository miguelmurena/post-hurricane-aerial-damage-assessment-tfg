#!/bin/bash
# One manual invocation: five strict-source R160 flips plus mild brightness models, maximum five-hour window.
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
log_dir="outputs/local_context/yolov8_uav_orthomosaic_flips_brightness_seed17/logs"
mkdir -p "$log_dir"
log_path="$log_dir/terminal_$(date +%Y%m%d_%H%M%S)_$$.log"
export PYTHONUNBUFFERED=1
export YOLO_OFFLINE=true
export YOLO_AUTOINSTALL=false
echo "Cinco modelos R160 + flips + brillo, seed17; cada ortomosaico queda fuera una vez, con evaluación fija."
echo "Límite: cinco horas incluyendo comprobaciones y evaluación; puede quedar trabajo pendiente."
echo "Conserva los modelos terminados; no inicia otros candidatos ni repite entrenamientos parciales."
echo "Deja el Mac conectado a la corriente, con la tapa y esta terminal abiertas."
echo "Registro: $PWD/$log_path"
if [[ -x /usr/bin/caffeinate ]]; then
  /usr/bin/caffeinate -i .venv/bin/python -m scripts.run_yolov8_uav_orthomosaic_flips_brightness_seed17 --execute 2>&1 | tee "$log_path"
else
  .venv/bin/python -m scripts.run_yolov8_uav_orthomosaic_flips_brightness_seed17 --execute 2>&1 | tee "$log_path"
fi
