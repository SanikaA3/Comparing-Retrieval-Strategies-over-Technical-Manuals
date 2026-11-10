#!/usr/bin/env bash
# Source from task3.sh; keep the shared cache in the project unless overridden.
TASK3_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HOME="${HF_HOME:-$TASK3_ROOT/.cache/huggingface}"
export NLTK_DATA="${NLTK_DATA:-$TASK3_ROOT/.cache/nltk_data}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME" "$NLTK_DATA"
if [[ -n "${TASK3_PYTHON:-}" ]]; then
    TASK3_PY="$TASK3_PYTHON"
elif [[ -x "$TASK3_ROOT/.venv/bin/python" ]]; then
    TASK3_PY="$TASK3_ROOT/.venv/bin/python"
else
    TASK3_PY="$(command -v python || command -v python3)"
fi
export TASK3_PY
