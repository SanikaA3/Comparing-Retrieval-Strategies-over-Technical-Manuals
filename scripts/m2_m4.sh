#!/usr/bin/env bash
# Run M2 and M4 end to end. Mirrors scripts/task3.sh and shares its environment,
# Python and pinned checkpoints, so the numbers are comparable to the baselines.
#
#   bash scripts/m2_m4.sh prepare     # downloads every pinned checkpoint
#   bash scripts/m2_m4.sh retrieval   # no GPU, gives every R@5 and latency
#   bash scripts/m2_m4.sh generate    # GPU: 5 conditions x 480 questions
#   bash scripts/m2_m4.sh evaluate    # no GPU, gives ROUGE-L and Token F1
#   bash scripts/m2_m4.sh calibrate   # GPU, check counts.failed is zero first
#   bash scripts/m2_m4.sh judge       # GPU, gives Pass%
#   bash scripts/m2_m4.sh report      # prints the table rows
#   bash scripts/m2_m4.sh confusion   # twin-manual error analysis, no GPU
set -euo pipefail
source "$(dirname "$0")/task3_env.sh"
cd "$TASK3_ROOT"

RUN_DIR="${M2M4_RUN_DIR:-results/m2_m4}"
BGE_REVISION="${BGE_REVISION:-5c38ec7c405ec4b44b94cc5a9bb96e735b38267a}"
RERANKER_REVISION="${RERANKER_REVISION:-2cfc18c9415c912f9d8155881c133215df768a70}"
INDEX="${M2M4_INDEX:-artifacts/m1-para512-${BGE_REVISION}.npz}"
POOL="${M2M4_POOL:-50}"
DEVICE="${M2M4_DEVICE:-cuda}"
COMMON=(--device "$DEVICE" --batch-size "${M2M4_BATCH:-32}")

case "${1:-help}" in
  prepare)
    "$TASK3_PY" prepare_baselines.py
    "$TASK3_PY" scripts/prepare_m2_m4.py
    ;;
  retrieval)
    # M4 first: it replays M3's saved pools, needs no dense index and finishes
    # quickly, so an interruption during M2 does not cost both results.
    # original-hybrid is the control that separates what reranking adds on top of
    # contextual descriptions from what it adds on top of the plain corpus.
    for source in partial_m3_100-hybrid original-hybrid; do
      "$TASK3_PY" run_m4.py \
        --candidates m3_pilot/results/top50_candidates.jsonl.gz \
        --source-method "$source" --pool-size "$POOL" \
        --reranker-revision "$RERANKER_REVISION" "${COMMON[@]}" \
        --output-dir "results/retrieval/m4-${source}"
    done
    # M1 builds the dense index that M2 then reuses, and gives the row that makes
    # M2's gain readable.
    "$TASK3_PY" run_dense.py --unit para512 --regime open-corpus \
      --revision "$BGE_REVISION" --index "$INDEX" "${COMMON[@]}" \
      --output-dir results/retrieval/m1-para512-open-corpus
    # M3 as an evaluator run: no model, it exports its published pool so M3
    # can be scored and replayed like the others. M4 reranks exactly this.
    "$TASK3_PY" run_m3_export.py \
      --candidates m3_pilot/results/top50_candidates.jsonl.gz \
      --output-dir results/retrieval/m3-partial_m3_100-hybrid
    # B1 on the same unit, so the confusion analysis spans lexical through
    # reranked rather than starting at dense.
    "$TASK3_PY" run_bm25.py --unit para512 --regime open-corpus \
      --output-dir results/retrieval/b1-para512-open-corpus
    # M1-H is the ranking M2 reorders, and the confusion analysis needs it as
    # the row that reranking is measured against.
    "$TASK3_PY" run_hybrid.py --unit para512 --regime open-corpus \
      --revision "$BGE_REVISION" --index "$INDEX" "${COMMON[@]}" \
      --output-dir results/retrieval/m1-h-para512-open-corpus
    # M2 last: its hybrid first stage ranks the whole corpus for every question.
    "$TASK3_PY" run_rerank.py --unit para512 --regime open-corpus \
      --revision "$BGE_REVISION" --reranker-revision "$RERANKER_REVISION" \
      --first-stage m1-h --pool-size "$POOL" --index "$INDEX" "${COMMON[@]}" \
      --output-dir results/retrieval/m2-para512-open-corpus
    ;;
  generate|evaluate|judge|report)
    "$TASK3_PY" run_m2_m4_answers.py --run-dir "$RUN_DIR" --stage "$1"
    ;;
  confusion)
    "$TASK3_PY" scripts/analyze_manual_confusion.py \
      --run-dir results/retrieval/b1-para512-open-corpus \
      --run-dir results/retrieval/m1-para512-open-corpus \
      --run-dir results/retrieval/m1-h-para512-open-corpus \
      --run-dir results/retrieval/m2-para512-open-corpus \
      --run-dir results/retrieval/m3-partial_m3_100-hybrid \
      --run-dir results/retrieval/m4-partial_m3_100-hybrid \
      --output results/manual_confusion
    ;;
  calibrate)
    "$TASK3_PY" scripts/run_calibration.py
    ;;
  full)
    bash "$0" retrieval
    bash "$0" calibrate
    "$TASK3_PY" run_m2_m4_answers.py --run-dir "$RUN_DIR" --stage all
    bash "$0" confusion
    ;;
  *)
    awk '/^set -euo/{exit} NR > 1' "$0"
    [[ "${1:-help}" == help ]]
    ;;
esac
