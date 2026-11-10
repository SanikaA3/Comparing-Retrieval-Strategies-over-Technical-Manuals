# Baseline results

**Status: COMPLETE**

Populations are separated below. Do not compare primary scores with common scores.

## Common comparison: 480 answerable questions

| Condition | Status | Expected | Success | Failed | Missing | Lexical n | ROUGE-L F1 | Token F1 | Exact | Contains |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b0 | COMPLETE | 480 | 480 | 0 | 0 | 480 | 0.1400 | 0.1391 | 0.0000 | 0.0187 |
| b1_oracle | COMPLETE | 480 | 480 | 0 | 0 | 480 | 0.4862 | 0.4505 | 0.0292 | 0.2708 |
| b1_open | COMPLETE | 480 | 480 | 0 | 0 | 480 | 0.3758 | 0.3475 | 0.0229 | 0.2271 |
| b2 | COMPLETE | 480 | 480 | 0 | 0 | 480 | 0.5303 | 0.4767 | 0.0271 | 0.3167 |

Refusal rates use gold-population denominators:

| Condition | Correct abstention | Unanswerable n | Answer on unanswerable | Over-refusal | Answerable n |
| --- | --- | --- | --- | --- | --- |
| b0 | — | 0 | — | 0.2896 | 480 |
| b1_oracle | — | 0 | — | 0.0667 | 480 |
| b1_open | — | 0 | — | 0.2437 | 480 |
| b2 | — | 0 | — | 0.0208 | 480 |

LLM judge:

| Condition | Status | Mean score | Pass rate | Scored n | Eligible n | Pass threshold |
| --- | --- | --- | --- | --- | --- | --- |
| b0 | complete | 4.2354 | 0.7688 | 480 | 480 | 4 |
| b1_oracle | complete | 4.8187 | 0.9563 | 480 | 480 | 4 |
| b1_open | complete | 4.8063 | 0.9542 | 480 | 480 | 4 |
| b2 | complete | 4.8688 | 0.9708 | 480 | 480 | 4 |

## Primary evaluation: 595 questions; B0 and B1 only

| Condition | Status | Expected | Success | Failed | Missing | Lexical n | ROUGE-L F1 | Token F1 | Exact | Contains |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b0 | COMPLETE | 595 | 595 | 0 | 0 | 510 | 0.1428 | 0.1423 | 0.0000 | 0.0176 |
| b1_oracle | COMPLETE | 595 | 595 | 0 | 0 | 510 | 0.4864 | 0.4513 | 0.0275 | 0.2608 |
| b1_open | COMPLETE | 595 | 595 | 0 | 0 | 510 | 0.3767 | 0.3489 | 0.0216 | 0.2196 |

Refusal rates use gold-population denominators:

| Condition | Correct abstention | Unanswerable n | Answer on unanswerable | Over-refusal | Answerable n |
| --- | --- | --- | --- | --- | --- |
| b0 | 0.6706 | 85 | 0.3294 | 0.2824 | 510 |
| b1_oracle | 0.9882 | 85 | 0.0118 | 0.0647 | 510 |
| b1_open | 0.9412 | 85 | 0.0588 | 0.2412 | 510 |

LLM judge:

| Condition | Status | Mean score | Pass rate | Scored n | Eligible n | Pass threshold |
| --- | --- | --- | --- | --- | --- | --- |
| b0 | complete | 4.2196 | 0.7647 | 510 | 510 | 4 |
| b1_oracle | complete | 4.8157 | 0.9569 | 510 | 510 | 4 |
| b1_open | complete | 4.8000 | 0.9529 | 510 | 510 | 4 |

## Retrieval: common 480-question population only

| Condition | Evaluated n | Unit | Recall@5 | Recall@10 | MRR |
| --- | --- | --- | --- | --- | --- |
| b1_oracle | 480 | page | 0.8688 | 0.9125 | 0.7198 |
| b1_open | 480 | page | 0.6750 | 0.7458 | 0.5610 |

## Notes

- Lexical means use successful answerable generations only; failures and missing rows are not zero scores.
- Refusal-rate denominators are the full selected gold populations; inspect generation failures alongside rates.
- Null means unavailable or not applicable; zero means a reported measured zero.
- Judge results are optional and reported only when judge_report.json exists; no judge score is inferred.
- Retrieval metrics are shown only on the B1 common 480-question rows.
