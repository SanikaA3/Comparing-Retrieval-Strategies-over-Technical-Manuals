#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/task3_env.sh"
cd "$TASK3_ROOT"
stage="${1:-help}"
case "$stage" in
  prepare)
    "$TASK3_PY" prepare_baselines.py
    ;;
  plan)
    "$TASK3_PY" run_baselines.py --plan
    ;;
  preflight)
    "$TASK3_PY" run_baselines.py --preflight
    ;;
  smoke)
    "$TASK3_PY" run_baselines.py --preflight
    "$TASK3_PY" run_baselines.py --limit 12 --run-dir results/smoke
    "$TASK3_PY" evaluate_baselines.py --run-dir results/smoke --allow-incomplete
    "$TASK3_PY" summarize_baselines.py --run-dir results/smoke --allow-incomplete
    ;;
  retrieval)
    "$TASK3_PY" run_bm25.py --unit page --regime oracle-document --output-dir results/baselines/retrieval/oracle-document
    "$TASK3_PY" run_bm25.py --unit page --regime open-corpus --output-dir results/baselines/retrieval/open-corpus
    ;;
  full)
    "$TASK3_PY" run_baselines.py --preflight
    "$TASK3_PY" run_baselines.py --run-dir results/baselines
    bash scripts/task3.sh retrieval
    "$TASK3_PY" evaluate_baselines.py --run-dir results/baselines
    "$TASK3_PY" summarize_baselines.py --run-dir results/baselines
    ;;
  evaluate)
    "$TASK3_PY" evaluate_baselines.py --run-dir results/baselines
    "$TASK3_PY" summarize_baselines.py --run-dir results/baselines
    ;;
  calibrate)
    "$TASK3_PY" scripts/run_calibration.py
    ;;
  judge)
    "$TASK3_PY" evaluate_baselines.py --run-dir results/baselines --judge
    "$TASK3_PY" summarize_baselines.py --run-dir results/baselines
    ;;
  test)
    "$TASK3_PY" -m pytest -q tests
    ;;
  *)
    echo 'Usage: bash scripts/task3.sh {prepare|plan|preflight|smoke|retrieval|full|evaluate|calibrate|judge|test}'
    [[ "$stage" == help ]]
    ;;
esac
