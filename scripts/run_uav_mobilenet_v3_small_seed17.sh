#!/bin/bash
# Exactly ten classifier runs, manually launched by Miguel.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ "$(git branch --show-current)" != "miguel/uav-preprocessing" ]]; then
  echo "La rama activa debe ser miguel/uav-preprocessing. No se ha cambiado." >&2
  exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
  echo "Falta .venv/bin/python. No se instalará nada automáticamente." >&2
  exit 1
fi
log_dir="outputs/local_context/uav_mobilenet_v3_small_seed17/logs"
mkdir -p "$log_dir"
log_path="$log_dir/terminal_$(date +%Y%m%d_%H%M%S)_$$.log"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$PWD/outputs/local_context/uav_mobilenet_v3_small_seed17/matplotlib_cache"
echo "MobileNetV3 Small: solo categoría de daño por edificio. R160 sin augmentación y con flips."
echo "Diez entrenamientos de 30 épocas y diez evaluaciones, seed17; cinco ortomosaicos separados."
echo "Sin límite de horas: continuará hasta completar los diez entrenamientos y sus evaluaciones."
echo "No se repiten entrenamientos parciales ni se inicia otro modelo o semilla."
echo "Deja el Mac conectado a la corriente, con la tapa y esta terminal abiertas."
echo "Registro: $PWD/$log_path"
if [[ -x /usr/bin/caffeinate ]]; then
  /usr/bin/caffeinate -i .venv/bin/python -m scripts.run_uav_mobilenet_v3_small_seed17 --execute 2>&1 | tee "$log_path"
else
  .venv/bin/python -m scripts.run_uav_mobilenet_v3_small_seed17 --execute 2>&1 | tee "$log_path"
fi
