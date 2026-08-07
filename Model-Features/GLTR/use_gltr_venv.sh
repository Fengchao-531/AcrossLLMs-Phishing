#!/usr/bin/env bash

set -euo pipefail

VENV_DIR="/home/fche0036/pk79_scratch/fche0036/.venv"
USER_SITE="/home/fche0036/.local/lib/python3.9/site-packages"

if [[ ! -d "${VENV_DIR}" ]]; then
  echo "Error: venv not found: ${VENV_DIR}"
  exit 1
fi

if [[ ! -d "${USER_SITE}" ]]; then
  echo "Error: user site-packages not found: ${USER_SITE}"
  exit 1
fi

source "${VENV_DIR}/bin/activate"
export PYTHONPATH="${USER_SITE}:${PYTHONPATH:-}"

echo "Activated venv: ${VENV_DIR}"
echo "Added user site-packages: ${USER_SITE}"
echo "Python: $(python -c 'import sys; print(sys.executable)')"

exec "${SHELL:-/bin/bash}" -i
