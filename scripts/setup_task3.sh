#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
TASK3_BOOTSTRAP_PY="${TASK3_PYTHON:-python3}"
"$TASK3_BOOTSTRAP_PY" -c 'import sys; assert sys.version_info >= (3,10), "Python 3.10+ required; use Python 3.11 or your existing conda environment"'
if [[ ! -x .venv/bin/python ]]; then
    "$TASK3_BOOTSTRAP_PY" -m venv .venv
fi
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-task3.txt
.venv/bin/python -m pip check
echo 'Setup complete. Next: bash scripts/task3.sh prepare'
