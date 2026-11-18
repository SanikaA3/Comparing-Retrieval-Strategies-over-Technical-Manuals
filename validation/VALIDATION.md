# Validation record

This record distinguishes actual computation from offline test fixtures.

## Offline implementation tests

303 passed, 95 subtests passed in 6.01s

Tests cover existing evaluator behavior, declared 595/480 populations, GPU-loading arguments via mocks, checkpoint recovery/retry, context budgets, canonical output, stale judge handling, refusal compatibility, and generation-to-evaluation-to-summary integration. Synthetic test predictions exist only inside temporary test directories; they are not project results.

## Real pinned-tokenizer preflight

PASS: 480 complete gold pages fit. Largest oracle prompt: 4175 tokens.

Qwen/Qwen3-8B tokenizer and chat template were actually downloaded at the exact commit in configs/model_lock.json. This check did not download model weights or run model inference. The maximum is the complete prompt length under this tokenizer, including instructions and source header.

## Real BM25 retrieval runs

Both regimes were actually run on the supplied parsed corpus, using the unchanged retriever, 2,055 page units, NLTK 3.9.2 lowercase word tokenization, rank-bm25 0.2.2, and all 20 manuals as open-corpus candidates.

| Regime | Scored questions | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|---:|
| oracle-document | 480 | 0.86875 | 0.91250 | 0.719790 |
| open-corpus | 480 | 0.67500 | 0.74583 | 0.560960 |

The per-question outputs and aggregate JSON files are included in validation/retrieval/. These are retrieval findings, not generated-answer quality scores. The full workflow reruns retrieval in results/baselines/retrieval/ to keep the submitted result bundle self-contained.

## Not validated here

No Qwen3-8B answer generation, real LLM judging, GPU memory/speed measurement, PACE allocation, or scheduler execution was performed in this development environment. These must be verified by the user with smoke on the allocated GPU. A successful mocked GPU-loading test is not a successful GPU inference run.

## Static checks

All Python files parse, and bash -n accepts the packaged shell scripts and Slurm template. Existing source corpus, benchmark, BM25 implementation, and retrieval scorer were preserved.
