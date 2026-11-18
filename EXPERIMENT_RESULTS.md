# Baseline experiment results

Sangyup Lee — November 10, 2026

I ran the team's Task 3 baseline implementation on Google Colab with an NVIDIA L4 GPU. The workflow was **run the experiment code → save the original outputs → summarize the results and correct explicit-refusal scoring errors under the existing rubric**. The existing generation and evaluation source files were not changed. The added post-processing script operates on saved outputs without rerunning a model.

## Experiment setup

All conditions used Qwen3-8B in BF16, seed 42, greedy decoding with thinking disabled, and at most 256 generated tokens. The input limit was 8,192 tokens and the context budget was 6,144 tokens. The model and tokenizer revision was `b968826d9c46dd6066d109eabc6255188de91218`. No model training was performed.

| Condition | Information supplied to the answer generator |
|---|---|
| B0 | Question and target-device identity, without manual text |
| B1 oracle-document | Up to five BM25-retrieved pages from the target manual |
| B1 open-corpus | Up to five BM25-retrieved pages from all 20 manuals |
| B2 | The complete gold page context specified by the dataset |

I ran the provided tests, data/model preparation, input-length preflight, a small smoke test, full answer generation, retrieval and lexical/abstention evaluation, judge calibration, and LLM-as-judge evaluation. The source fingerprints, resolved environment, and logs are preserved under `results/run_environment/` inside [the raw-output archive](results/raw_experiment_outputs.zip). The experiment follows the existing [START_HERE.md](START_HERE.md) protocol.

All 2,265 answers were generated successfully with no missing or empty answers. B0 and each B1 condition used 595 questions, comprising 510 answerable and 85 unanswerable questions. B2 used the common set of 480 answerable questions with usable gold pages. There were 2,010 unique eligible LLM judgments, all completed without inference, JSON, or schema failures. Common and primary evaluation tables overlap and must not be added together.

## Common comparison: the same 480 answerable questions

ROUGE-L F1 and Token F1 measure answer overlap, not classification accuracy. The supplied evaluator computes Token F1 using sets of whitespace-separated tokens.

| Condition | ROUGE-L F1 | Token F1 | Answerable-question refusal rate |
|---|---:|---:|---:|
| B0 | 0.1400 | 0.1391 | 28.96% |
| B1 oracle-document | 0.4862 | 0.4505 | 6.67% |
| B1 open-corpus | 0.3758 | 0.3475 | 24.38% |
| B2 | 0.5303 | 0.4767 | 2.08% |

| Retrieval condition | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|
| B1 oracle-document | 0.8688 | 0.9125 | 0.7198 |
| B1 open-corpus | 0.6750 | 0.7458 | 0.5610 |

Providing retrieved manual text improved both overlap metrics relative to B0. Restricting retrieval to the target manual performed better than searching all manuals, while providing gold pages achieved the highest overlap scores. This supports retrieval quality as a limitation in this run; it does not establish significance or consistency across seeds.

## Raw and refusal-corrected LLM scores

The existing five-point rubric assigns score 1 to refusal of an answerable question. A score of at least 4 counts as passing. The judge nevertheless often assigned 5 to an explicit refusal. For example, it gave 5 to “I cannot answer this question.” when the reference answer specified a Bluetooth range of about 33 feet or 10 meters.

The following are **post-hoc, rule-corrected judge scores**, not a new inference run or independently verified human accuracy. All rows below use the common 480 questions.

| Condition | Raw mean / 5 | Corrected mean / 5 | Raw pass rate | Corrected pass rate | Corrected passing answers |
|---|---:|---:|---:|---:|---:|
| B0 | 4.2354 | 3.0854 | 76.88% | 48.13% | 231 / 480 |
| B1 oracle-document | 4.8187 | 4.5521 | 95.63% | 88.96% | 427 / 480 |
| B1 open-corpus | 4.8063 | 3.8625 | 95.42% | 71.88% | 345 / 480 |
| B2 | 4.8688 | 4.7938 | 97.08% | 95.21% | 457 / 480 |

The added script applies the same rule to every condition: on a gold-answerable question with a successful generation and completed judgment, set the derived score to 1 when the original abstention evaluator marks `is_abstention=true`, `ambiguous=false`, and both response and scoring classifications as `explicit_abstention`. Every other score stays unchanged. Unanswerable questions remain outside the judge denominator. Ambiguous or mixed answer/refusal classifications are not corrected.

There were 310 unique eligible explicit refusals. Of these, 309 were exactly “I cannot answer this question.” The remaining B2 response said the manual did not specify a lubricant and then refused; the reference answer was “cutting lubricant.” That case is recorded in the audit manifest. Five refusals already had score 1; the other **305 unique scores** were corrected. Shared common/primary questions are counted once in this total.

Generated answers, raw judge scores and rationales, retrieval results, lexical metrics, and abstention labels are preserved unchanged. Derived scores are stored separately, with a per-question audit trail. The large raw outputs are ZIP-compressed for web upload; their file contents are unchanged and verified byte-for-byte. Percentages in this document use ordinary half-up rounding; machine-readable files retain full precision.

The correction addresses only explicit-refusal errors. Other judge errors can remain. The same Qwen3-8B checkpoint generated and judged the answers, so the judge is not an independent evaluator. On the 20 supplied synthetic calibration cases, exact agreement with the provisional targets was 50% and agreement within one point was 90%; these are calibration diagnostics, not benchmark accuracy or independently validated human labels. The evaluation [README](evaluation/answer/README.md) describes the rubric and pass threshold as provisional and calls for team approval before final reporting. The documented correction is provided for team review.

## Primary population and files

The separate primary evaluation uses 595 questions per B0/B1 condition. Only its 510 answerable questions enter judge means and pass rates; its 85 unanswerable questions are evaluated through abstention statistics. Corrected primary judge pass rates are 48.43% for B0, 89.22% for B1 oracle-document, and 71.96% for B1 open-corpus. Correct abstention on the 85 unanswerable questions is 57/85, 84/85, and 80/85 respectively. These figures must not be compared directly with B2's common-population scores.

| Location | Contents |
|---|---|
| [results/raw_experiment_outputs.zip](results/raw_experiment_outputs.zip) | Unmodified raw outputs, including `results/baselines/`, calibration files, runtime records, and smoke summaries; compressed only to make web upload smaller |
| [results/original_summary](results/original_summary/) | Unmodified original summary tables, available to read without extracting the archive |
| [results/judge_calibration](results/judge_calibration/) | Unmodified synthetic judge-calibration outputs |
| [results/judge_refusal_correction/summary.md](results/judge_refusal_correction/summary.md) | Raw/corrected comparison for both populations |
| [results/judge_refusal_correction/summary.csv](results/judge_refusal_correction/summary.csv) | Derived summary including unchanged lexical, retrieval, and abstention metrics |
| [results/judge_refusal_correction/per_question_scores.csv](results/judge_refusal_correction/per_question_scores.csv) | Raw and corrected score for every evaluation row |
| [results/judge_refusal_correction/changed_scores.csv](results/judge_refusal_correction/changed_scores.csv) | Unique changed cases, answers, references, original rationale, and correction reason |
| [results/judge_refusal_correction/audit_manifest.json](results/judge_refusal_correction/audit_manifest.json) | Rule, input/script hashes, completion checks, and the noncanonical refusal case |
| `results/run_environment/` inside the raw archive | Resolved package versions, configuration, execution logs, original Colab launcher, source fingerprints, and archive provenance |
| `results/smoke/` inside the raw archive | Original development-only summaries; full smoke outputs remain in the original Drive download |

## Reproduce the post-processing

From the repository root, run:

```bash
python scripts/postprocess_judge_refusals.py
```

This uses only Python's standard library and needs no GPU, model download, or additional generation. If `results/baselines/` is present, it reads that directory. Otherwise, it verifies the raw archive checksum, temporarily extracts the archive, and reads the same raw files. It writes the six derived files to `results/judge_refusal_correction/`; no manual extraction is needed. It checks population membership, generation/judge completion, consistency of shared questions, agreement with original aggregates, and unchanged input hashes. Repeated execution on the same inputs produces identical derived files.

The archived Colab launcher records the original Drive layout, `NLP_Project/{baselines, colab_runner.py, Run_Baselines_Colab.ipynb}`; it is retained for provenance. The existing repository source is not duplicated in this results contribution.
