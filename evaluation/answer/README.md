# Answer evaluation

This package evaluates generated answers for the TechManualQA-700 experiments.
It provides the benchmark's four lexical metrics, deterministic abstention
tracking, and an optional Qwen3 LLM-as-judge pass. It keeps retrieval evaluation
separate, but preserves arbitrary retrieval provenance so answer failures can
later be joined to retrieval results by question, method, and regime.

The evaluator always loads benchmark questions through `corpus.load_questions()`.
It never reads the benchmark JSONL directly and never uses row position to join
predictions to questions.

## Canonical prediction JSONL

One file represents one `(method, retrieval_regime)` experiment. Each line is a
JSON object with exactly these required fields:

| Field | Type | Meaning |
|---|---|---|
| `question_id` | nonempty string | A known benchmark question ID. |
| `method` | nonempty string | Baseline or retrieval method identifier. |
| `retrieval_regime` | nonempty string | Experimental retrieval regime. |
| `generated_answer` | string | Generated text; the empty string is valid. |
| `generation_status` | `"success"` or `"failed"` | Whether generation completed successfully. |

The only optional top-level field is `metadata`, which must be a JSON object.
Its contents are preserved unchanged. Store retrieval provenance such as ranked
unit IDs, source manual IDs, pages, scores, and latency there rather than adding
new top-level fields.

Example:

```json
{"question_id":"q_0042","method":"bm25","retrieval_regime":"open-corpus","generated_answer":"The AX100 requires 120 V AC.","generation_status":"success","metadata":{"retrieved_units":[{"unit_id":"ax200:p12:0","doc_id":"ax200","page":12,"rank":1},{"unit_id":"ax100:p8:0","doc_id":"ax100","page":8,"rank":2}],"generation_latency_seconds":1.27}}
```

The example IDs are illustrative; real files must use IDs returned by
`corpus.load_questions()`.

These states are deliberately different:

- **Missing prediction:** the question has no row. Official runs reject this;
  development runs represent it as `missing_prediction`.
- **Failed generation:** a row exists with `generation_status: "failed"`.
  This counts toward prediction completeness but is not lexically scored or
  treated as an abstention.
- **Successful empty response:** a row has `generation_status: "success"` and
  `generated_answer: ""`. It receives the benchmark's empty-answer lexical
  scores and the separate abstention outcome `empty_response`; it is not an
  explicit refusal.
- **Explicit abstention:** a successful nonempty response matches the versioned,
  conservative refusal detector. Missing, failed, and empty responses never
  count as correct abstentions.

Files are rejected for malformed JSON, blank rows, missing or unknown fields,
wrong types, duplicate or unknown question IDs, empty input, or mixed methods
or retrieval regimes. A structurally valid partial file is allowed to load;
the command-line completeness policy is applied afterward.

## Running lexical and abstention evaluation

An official run requires one row for every answer-eligible question:

```bash
python -m evaluation.answer.cli evaluate \
  --predictions outputs/bm25-open-corpus.jsonl \
  --output-dir reports/bm25-open-corpus
```

For a partial development batch, explicitly allow missing predictions:

```bash
python -m evaluation.answer.cli evaluate \
  --predictions outputs/development.jsonl \
  --output-dir reports/development \
  --allow-incomplete
```

Development output still contains all 595 eligible questions. Absent rows are
marked `missing_prediction`, and the manifest sets `evaluation_complete` and
`official_report_ready` to `false`. A complete file can contain failed
generations; prediction completeness and generation success are separate.

The non-judge command writes these files atomically:

- `per_question.jsonl`: normalized question data, experiment identity,
  generation status, preserved metadata, lexical scores, and abstention result.
- `lexical_report.json`: overall, strict/non-strict, category, manual, scoring
  population, and per-manual macro summaries.
- `abstention_report.json`: primary and full-only populations plus grouped
  summaries.
- `evaluation_manifest.json`: input identity, submitted/missing/success/failed
  counts, completeness policy, and official-readiness flags.

## Evaluation population

Answer evaluation includes questions whose `scoring` value is `full` or
`answers_only`:

| Population | Total | Answerable | Unanswerable |
|---|---:|---:|---:|
| Primary answer evaluation | 595 | 510 | 85 |
| `scoring="full"` sensitivity population | 560 | 480 | 80 |

The 35 Tesla questions are `answers_only`: their answer text is usable, but
their page labels are not. Five of those questions are unanswerable, producing
the apparent 85-versus-80 discrepancy. The abstention report uses 85 as its
primary denominator and separately reports the 80 full-only questions for
sensitivity analysis. Retrieval evaluation remains restricted to the 560
`full` questions and belongs to the retrieval-evaluation pipeline.

Lexical metrics are calculated only for successful answerable generations.
Unanswerable rows always have `lexical_scores: null`; the string
`"Not Answered"` is never treated as a reference answer. The 510 answerable
questions contain 313 strict and 197 non-strict rows, which are reported
separately.

## Metric interpretation

The lexical functions reproduce the benchmark authors' `qa_benchmark.py`
behavior:

- **Exact match:** lowercase and trim the two strings, then test equality.
  Punctuation and internal whitespace remain significant.
- **Contains match:** test whether the normalized reference is a substring of
  the normalized prediction. This can credit a correct reference embedded in a
  longer answer.
- **ROUGE-L:** longest-common-subsequence precision, recall, and F1 from
  `rouge-score`, with stemming enabled. It rewards ordered sequence overlap
  without requiring a contiguous match.
- **Token F1:** lowercase, trim, split on whitespace, convert tokens to sets,
  and calculate overlap F1. Duplicate tokens do not add weight; punctuation is
  not removed.

Every lexical average reports its scored-answer denominator. Per-manual macro
scores weight manuals equally; question-weighted scores weight every question
equally.

Abstention outcomes are gold-relative:

- `correct_abstention`: explicit refusal on an unanswerable question.
- `answer_on_unanswerable`: answer attempt on an unanswerable question.
- `over_refusal`: explicit refusal on an answerable question.
- `answer_attempt_answerable`: answer attempt on an answerable question.

Missing predictions, failed generations, and successful empty responses remain
separate operational outcomes. Ambiguous detector results are visible in the
diagnostics and conservatively count as answer attempts. Rates use all gold
questions in the relevant denominator, including operational failures:

- correct-abstention rate = correct abstentions / gold-unanswerable questions;
- answer-on-unanswerable rate = answer attempts / gold-unanswerable questions;
- over-refusal rate = over-refusals / gold-answerable questions;
- answer-attempt coverage = answer attempts / gold-answerable questions.

## Optional Qwen3 judging

Judge only successful, nonempty, answerable responses by adding `--judge` and
pinning an exact 40-character Hugging Face commit hash:

```bash
python -m evaluation.answer.cli evaluate \
  --predictions outputs/bm25-open-corpus.jsonl \
  --output-dir reports/bm25-open-corpus \
  --judge \
  --model-id Qwen/Qwen3-8B \
  --revision 0123456789abcdef0123456789abcdef01234567 \
  --max-new-tokens 256 \
  --pass-threshold 4
```

Use `--tokenizer-revision` when the tokenizer must be pinned separately. It
defaults to the model revision. Use `--checkpoint PATH` to override the default
`<output-dir>/judge_checkpoint.jsonl`.

The judge sees only the question, reference answer, and generated answer. It
does not see method, retrieval regime, manual identity, lexical scores, or
retrieval metadata. Qwen3 thinking is disabled and decoding is greedy with one
beam. The provisional rubric scores factual correctness from 1 through 5:

1. incorrect;
2. mostly incorrect;
3. partially correct;
4. mostly correct;
5. fully correct.

The provisional pass threshold is 4. Wrong model-specific specifications,
unsupported claims, material omissions, procedural errors, and unsafe
instructions are explicitly represented in the rubric. This rubric and the
threshold require team approval before final experimental reporting.

Judge-enabled runs additionally write `judge_report.json`. Its mean score and
pass rate include only completed, schema-valid judgments. Skipped and failed
judgments are never converted to zero or one. `completion_rate` is completed
judgments divided by eligible judgments, and the manifest distinguishes:

- prediction completeness (`evaluation_complete`);
- judge completeness (`judge_evaluation_complete`);
- readiness of the combined official report (`official_report_ready`).

Inference errors, invalid JSON, and schema-invalid responses have separate
statuses and counts. Their raw responses and error details remain in the
per-question output.

### Checkpoint reproducibility

The judge checkpoint is append-only. A cache key includes the question ID and
text, reference and generated answers, method, retrieval regime, exact model
and tokenizer revisions, prompt and schema versions, judge-input mode, and
decoding/quantization configuration. Completed compatible judgments are reused.
Failed, malformed, or incomplete judgments are retained diagnostically but
retried on the next run. Changing any relevant input or configuration creates
a new key instead of silently reusing a stale score.

Do not use a report filename as the checkpoint path. The CLI rejects paths
that would overwrite `per_question.jsonl`, a report, or the manifest.

## Synthetic calibration smoke test

Before a full benchmark run, evaluate the real judge on the 20 synthetic,
human-reviewable calibration cases:

```bash
python -m evaluation.answer.cli smoke-judge \
  --calibration evaluation/answer/judge_calibration_cases.jsonl \
  --output-dir reports/qwen3-calibration \
  --model-id Qwen/Qwen3-8B \
  --revision 0123456789abcdef0123456789abcdef01234567
```

This writes:

- `calibration_per_case.jsonl`: proposed label, parsed judgment, raw output,
  and per-case difference;
- `calibration_report.json`: exact-score agreement, agreement within one point,
  mean absolute score difference, coverage, failures, and disagreements for
  human review;
- `calibration_manifest.json`: synthetic/provisional labeling, exact revisions,
  prompt/schema versions, and decoding configuration.

The proposed human scores are calibration targets, not independently validated
ground truth. These outputs are synthetic calibration results and must not be
reported as TechManualQA experimental findings. Agreement statistics exclude
failed judgments and always expose their denominator.

## Runtime setup and hardware

Lexical and abstention evaluation require only the repository dependencies.
Real Qwen3 inference additionally requires compatible installations of
`transformers` and PyTorch; they are intentionally optional and are not added
to `requirements.txt` because CUDA/PyTorch installation differs between local,
Colab, and Georgia Tech PACE environments.

Qwen3-8B weights require roughly 16 GB in BF16/FP16 before runtime overhead.
Plan on a GPU with approximately 20 GB or more available memory for an
unquantized run; less memory generally requires an approved quantized setup.
CPU FP32 loading can require over 32 GB and is impractically slow for full
evaluation. The current CLI does not expose device placement or quantization,
so confirm the team runtime configuration and test the 20-case smoke command
before launching 510 eligible judgments.

Never use a floating `main` revision. Record the resolved model commit, tokenizer
commit, prompt/schema versions, maximum generated tokens, hardware, PyTorch and
Transformers versions, and any programmatic model-loading options in the final
experimental record.

## Troubleshooting

- **Unknown question ID:** regenerate IDs from `corpus.load_questions()` and
  join by `question_id`, never row order.
- **Mixed experiment identity:** write each method/regime pair to a separate
  canonical JSONL file.
- **Missing predictions:** submit all 595 rows for an official run or use
  `--allow-incomplete` only for development.
- **Empty canonical file:** at least one row is required to identify the
  experiment.
- **Revision validation error:** provide the exact 40-character model commit
  hash, and an exact tokenizer hash if specified.
- **Missing Transformers or PyTorch:** install a hardware-compatible optional
  inference environment; ordinary non-judge evaluation does not need it.
- **Model load error or out-of-memory:** verify the checkpoint, access rights,
  free RAM/VRAM, CUDA compatibility, and the approved placement/quantization
  plan. No score is manufactured when loading fails.
- **Invalid judge JSON or schema:** inspect `raw_response`, `error_class`, and
  `error_message`. The row is excluded from score aggregates and retried later.
- **Checkpoint warning:** malformed or interrupted rows are ignored safely.
  Conflicting completed rows for the same cache key are a hard error rather
  than silently overwriting a judgment.
- **Unexpected cache miss:** question text, reference answer, generated answer,
  experiment identity, prompt, revision, or decoding configuration changed.
  This invalidation is intentional.

## Integration boundaries

Baseline producers only need to emit canonical prediction JSONL. A future
adapter should translate an actual teammate schema into this format without
changing the evaluator. Retrieval evaluation remains independent. To analyze
twin-manual confusion, preserve retrieved manual/page/unit provenance inside
`metadata`; `per_question.jsonl` carries it through unchanged alongside the
target `doc_id`, answer metrics, abstention result, and optional judge result.

Real experimental findings still depend on teammate baseline outputs, a
team-approved judge checkpoint/rubric, and a tested GPU inference environment.
