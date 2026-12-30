#!/bin/bash
set -euo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
if [[ ! -x .venv/bin/python ]]; then
  echo ".venv/bin/python is missing. Stop and share this message with Codex."
  exit 1
fi
export PYTHONUNBUFFERED=1
if [[ "$(uname -s)" == Darwin ]] && command -v caffeinate >/dev/null; then
  exec caffeinate -i .venv/bin/python -m scripts.run_uav_pretrained_model_screen "$@"
else
  exec .venv/bin/python -m scripts.run_uav_pretrained_model_screen "$@"
fi
