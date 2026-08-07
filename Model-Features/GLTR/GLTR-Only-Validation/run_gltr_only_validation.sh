#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_SCRIPT="${SCRIPT_DIR}/evaluate_gltr_only_phishing.py"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ ! -f "${PYTHON_SCRIPT}" ]]; then
  echo "Error: evaluate_gltr_only_phishing.py not found at ${PYTHON_SCRIPT}"
  exit 1
fi

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Error: Python interpreter not found: ${PYTHON_BIN}"
  exit 1
fi

if ! "${PYTHON_BIN}" - <<'PY' >/dev/null 2>&1
import pandas
import PIL
import sklearn
PY
then
  echo "Error: required packages are missing for ${PYTHON_BIN}."
  echo "Expected to import: pandas, PIL, sklearn"
  exit 1
fi

echo "Running GLTR-only phishing validation..."
"${PYTHON_BIN}" "${PYTHON_SCRIPT}"
echo "Done."
