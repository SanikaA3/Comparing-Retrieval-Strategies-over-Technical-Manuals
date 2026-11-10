# Refusal-corrected judge summary

This is a post-hoc, rule-based correction, not a new model run or human grading.

For a successful generation on a gold-answerable question with a completed judge score, set the derived score to 1 only when the original abstention evaluator flags is_abstention=true, ambiguous=false, and both response and scoring classifications are explicit_abstention. Keep every other score unchanged. Apply identically to all four conditions.

Raw results remain unchanged inside `results/raw_experiment_outputs.zip` (internal path: `results/baselines/`). The existing rubric assigns score 1 to refusal of an answerable question. Passing still means score >= 4.

## Common population

Common compares the same 480 answerable questions across all conditions. Primary has 595 questions, with 510 answerable questions entering judge scores; B2 is absent. Never combine the two populations.

| Condition | Scored n | Raw mean | Corrected mean | Raw pass rate | Corrected pass rate | Changed scores |
|---|---:|---:|---:|---:|---:|---:|
| b0 | 480 | 4.2354 | 3.0854 | 76.88% | 48.13% | 138 |
| b1_oracle | 480 | 4.8187 | 4.5521 | 95.63% | 88.96% | 32 |
| b1_open | 480 | 4.8063 | 3.8625 | 95.42% | 71.88% | 114 |
| b2 | 480 | 4.8688 | 4.7938 | 97.08% | 95.21% | 9 |

## Primary population

Common compares the same 480 answerable questions across all conditions. Primary has 595 questions, with 510 answerable questions entering judge scores; B2 is absent. Never combine the two populations.

| Condition | Scored n | Raw mean | Corrected mean | Raw pass rate | Corrected pass rate | Changed scores |
|---|---:|---:|---:|---:|---:|---:|
| b0 | 510 | 4.2196 | 3.0980 | 76.47% | 48.43% | 143 |
| b1_oracle | 510 | 4.8157 | 4.5569 | 95.69% | 89.22% | 33 |
| b1_open | 510 | 4.8000 | 3.8647 | 95.29% | 71.96% | 120 |

## Scope and audit

- 305 unique (condition, question_id) scores changed; overlapping common/primary rows are counted once here.
- Generated answers, retrieval results, lexical metrics, abstention labels, and raw judge rationales are not edited.
- Missing/failed judgments are not assigned replacement scores; this script requires completed evaluation inputs.
- Unanswerable questions remain excluded from judge means and pass rates. Their abstention metrics are unchanged.
- Ambiguous or mixed answer/refusal classifications are not corrected. Original abstention classifications are preserved.
- The audit manifest separately records detected refusals whose text is not exactly 'I cannot answer this question.' for inspection against the reference answer.
- Other judge errors may remain. The same Qwen3-8B model generates and judges answers; these scores are not independent human accuracy.
- The source README calls the rubric and pass threshold provisional and requests team approval before final reporting. This correction is documented for team review, not presented as an approved new standard.

`per_question_scores.csv` retains raw and corrected scores for every population row. `changed_scores.csv` lists unique changes, the original judge rationale, and the correction reason. `audit_manifest.json` records source hashes and validation checks.
