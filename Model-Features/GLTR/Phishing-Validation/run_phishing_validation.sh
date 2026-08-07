#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_SCRIPT="${SCRIPT_DIR}/evaluate_phishing_features.py"
PYTHON_BIN="${PYTHON_BIN:-python}"

MODEL="gpt2"
DEVICE="auto"
BATCH_SIZE="8"
MAX_ROWS="0"
PROGRESS_EVERY="100"

if [[ ! -f "${PYTHON_SCRIPT}" ]]; then
  echo "Error: evaluate_phishing_features.py not found at ${PYTHON_SCRIPT}"
  exit 1
fi

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Error: Python interpreter not found: ${PYTHON_BIN}"
  exit 1
fi

if ! "${PYTHON_BIN}" - <<'PY' >/dev/null 2>&1
import torch
import transformers
import pandas
import PIL
import sklearn
PY
then
  echo "Error: required packages are missing for ${PYTHON_BIN}."
  echo "Expected to import: torch, transformers, pandas, PIL, sklearn"
  exit 1
fi

echo "Running phishing-oriented GLTR validation..."
"${PYTHON_BIN}" "${PYTHON_SCRIPT}" \
  --model "${MODEL}" \
  --device "${DEVICE}" \
  --batch-size "${BATCH_SIZE}" \
  --max-rows "${MAX_ROWS}" \
  --progress-every "${PROGRESS_EVERY}"

echo "Done."
