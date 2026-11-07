# Decisions guide — Weeks 8 and 9

Decisions already made in Week 7, why, and the traps that follow from them.
Read this before writing the harness or the baselines.

## Always go through `corpus.py`

Never read `TechManualQA_700.jsonl` or `data/processed/` directly. The dataset
mixes types -- `gt_page_number` is a **string**, `passed_strict_check` is a
**boolean** -- and a plain string comparison silently matches zero rows. That
bug already cost us once.

```python
import corpus
questions = corpus.load_questions()   # adds doc, gold_page, answerable, strict, scoring
units     = corpus.load_units(unit="page")       # or unit="para512"
pages     = corpus.page_index()                  # (doc_id, page_num) -> text, for B2
```

## Filter every evaluation by `scoring`

Four manuals are not the revision the benchmark was built on. Reasons are
recorded per manual in `manuals.json`.

| Metric family | Filter | Questions |
|---|---|---|
| Retrieval (Recall@k, MRR, nDCG) | `q["scoring"] == "full"` | **560** |
| Answer quality (ROUGE-L, judge) | `q["scoring"] in ("full", "answers_only")` | **595** |

Tesla is `answers_only`: it is the correct manual with every gold snippet
present, but reflowed pagination with no constant offset, so its page labels are
unusable while its text is fine. Answer metrics never read page labels.

The corpus always stays at **all 20 manuals** -- the excluded ones are still
open-corpus distractors, which is what makes that regime hard.

## Lexical answer metrics have a hard ceiling -- stratify or they look broken

Only **307 of 480** scored answerable rows are `strict`, meaning the gold snippet
is verbatim on its gold page. For the other 173 it is not verbatim even in the
authors' own parse, so `contains_match` and exact match **cannot** reach 1.0.
Expect a ceiling near 64%.

Report lexical metrics split by `q["strict"]`. An unstratified number will send
someone hunting a bug that does not exist.

## Abstention cannot be scored lexically

All unanswerable rows have `gt_answer_snippet == "Not Answered"` and pass
`passed_strict_check` trivially, so there is nothing lexical to match against.
Note the count: the dataset has 100 unanswerable questions but only **80** fall
in the 16 scored manuals, so that is the denominator for hallucination rate.
Scoring abstention needs either an explicit refusal-detection rule or the LLM
judge. Decide which before building, and
report hallucination rate on the unanswerable rows paired with over-refusal rate
on the answerable ones -- either is trivially gameable alone.

## Retrieval units and the Recall@k projection

`unit="page"` is the benchmark's own unit and reproduces their setup exactly.
Use it for the baseline. `unit="para512"` is the second condition.

With `para512`, several units can share a page, so **declare the projection rule
and keep it fixed**: dedupe retrieved units to distinct pages and keep the best
rank per page. "Top-5 units" is not "Recall@5 pages". Retrieve until *k distinct
pages* are covered, and report both views.

## Reuse the authors' metric code; do not reimplement

`data/processed/` deliberately follows their path convention, so their
`retrieval_benchmark.py` runs against our corpus unmodified. Use that as a
cross-check: our reimplementation should agree with it on per-question gold-page
rank. That is the strongest validation available and it is nearly free.

- `retrieval_benchmark.py` -- `_compute_mrr`, Recall@5, Recall@10
- `qa_benchmark.py` -- `exact_match`, `contains_match`, `rouge_l_f1`, `token_f1`

Their BM25 is `rank_bm25.BM25Okapi` over NLTK `word_tokenize`, lowercased. Match
it exactly for the reproduction. Add `rank-bm25` and `nltk` to requirements.

## Their dense baseline truncates 30.8% of the corpus -- disclose, do not silently fix

Measured with the real `bge-small-en-v1.5` tokenizer:

| unit | pages/units over 512 tok | corpus tokens discarded |
|---|---|---|
| `page` | 537 of 2055 (26.1%) | **30.8%** |
| `para512` | 0 | **0%** |

It is also wildly uneven -- DeWalt 26 of 28 pages, Tesla 212 of 300, versus 0 for
Samsung and Dyson -- so it biases per-manual comparisons, not just the average.
Run the authors' truncating config as the reproduction and `para512` as the
corrected condition. Reporting only the corrected one hides the finding; reporting
only theirs understates dense retrieval.

512 is architectural, not a setting: bge-small has 512 absolute position
embeddings and `transformers` warns that longer input "will result in indexing
errors". Raising it requires a different encoder, not a different parameter.

## The two regimes

- **oracle-document** -- restrict candidates to `q["doc"]`. The benchmark's own setting.
- **open-corpus** -- pool all 20 manuals: `corpus.load_units()` with no `docs` argument.

Report them separately. Open-corpus is harder and is contribution (i).

## Week 9 specifics

- **B2 (oracle context)** is nearly free: `corpus.page_index()[(doc, gold_page)]`.
- **B0 (closed-book)** and the LLM judge share one dependency -- a local Qwen3.
  Do that install once, early; it gates both Week 8 and Week 9.
- **B0 doubles as a contamination check.** Report it **per manual**: nine PDFs came
  from public archive snapshots, so a single aggregate number hides which manuals
  the model may have memorised.
- **Do not average over manuals naively.** Ford has 497 pages, Dyson 11. Report
  per-manual and macro-average, or Ford dominates every number.
- **Fix decoding** -- greedy, fixed seed, fixed max tokens -- and state it in the paper.

## Landmines

- **Do not re-chunk in Week 12.** Contextual prefixes belong in a side table keyed
  by `unit_id`. Re-chunking invalidates Weeks 9 through 11 and forces a full rerun.
  At `para512` that is 3,020 LLM calls, up 48% from page granularity.
- **`token_len` is tied to bge-small.** Swap encoders and `TARGET_TOKENS` changes
  meaning; units must be regenerated.
- **`para512` takes ~25s to build** and is not cached to disk. The packer re-tokenizes
  the growing candidate on every step, which measures as 36,972 tokenizer calls over
  23.4M characters against a 3.2M-character corpus -- a 7.2x overhead. That was left
  deliberately: the alternative is to sum per-part token counts as a conservative
  bound, which is correct only if you reason carefully about special tokens and
  subword merging, and it trades exact packing for subtle packing to save under a
  minute on a one-time step. If it ever becomes a bottleneck -- say a sweep rebuilding
  units repeatedly -- cache the unit list keyed by `unit_id` rather than making the
  packer approximate.
- **`corpus.page_index()` has no caller yet.** It exists for Week 9's B2 oracle
  condition: `page_index()[(doc, gold_page)]` is the whole of B2's context retrieval.
- **Some pages exist only via the raw-text fallback.** `pymupdf4llm` renders 20 pages
  across 6 manuals as empty despite holding extractable text -- `dyson_v12` page 7
  alone has 2110 characters and is the gold page for 4 scored questions.
  `parse_manuals.py` recovers them with raw extraction and tags them
  `extraction: "raw_fallback"`. Filter to `extraction == "pymupdf4llm"` if you need
  to reproduce the authors' corpus exactly; otherwise use everything.
- **Run `audit_corpus.py` after touching `corpus.py`.** It caught two real defects
  that the gold-label checks could not see.
