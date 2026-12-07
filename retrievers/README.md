# M1 dense retrieval

M1 ranks technical-manual passages by embedding similarity. It tests whether
semantic matching can retrieve relevant pages when questions and manuals use
different wording. B1 BM25 ranks by lexical matches. M2's BM25+dense fusion
consumes both ranked lists. M3 adds contextual descriptions to chunks before
indexing. M1 uses the original shared chunk text and IDs. The project stores
M3 prefixes in a separate side table keyed by unit ID, with a separate
embedding index and token-budget validation.

## Implementation

1. Load candidate units with `corpus.load_units(unit=...)` and questions
   with `corpus.load_questions()`.
2. Embed chunk text in batches with `BAAI/bge-small-en-v1.5`. The benchmark
   pinned both model and encoder tokenizer to
   `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`.
3. Embed each question with the same encoder, prepending
   `Represent this sentence for searching relevant passages: ` only to
   queries. Tokenization pads each batch and truncates at 512 tokens,
   including special tokens and any query instruction.
4. Take the first token's final hidden state (CLS pooling) in model evaluation
   and inference mode. Convert vectors to float32 and L2-normalize each
   chunk and question vector before scoring. Their dot product is cosine
   similarity.
5. Score every candidate for the chosen regime and sort by descending
   similarity. Exact ties follow corpus order. Return ranked units and
   scores with their original unit ID, manual ID, one-based page number,
   and extraction method.

The NumPy `.npz` index stores an ordered matrix of passage embeddings and a
manifest with unit provenance, encoder settings, a format version, and a
SHA-256 hash of the ordered units including their text. A missing index is
built and written by temporary-file replacement. An existing matching index
skips passage encoding. Queries are still encoded on each run. A corpus or
configuration mismatch raises an error. Use a new index path after changing
either. Device, batch size, and package versions are outside the manifest, so
record them separately for reproducibility. Floating-point scores can vary
across hardware and runtimes.

## Experimental setup

TechManualQA-700 supplies 700 questions over 20 manuals. All 20 manuals are
available as open-corpus candidates. The shared retrieval evaluator scores
480 answerable `full` questions with gold pages. It records the remaining
220 as skipped (80 without gold pages, 35 `answers_only`, 105 `none`).

| Setting | Candidate units |
| --- | --- |
| Page | 2,055 page units, with intentional encoder truncation at 512 tokens |
| Para512 | 3,040 budgeted chunks from the shared chunker, each within 512 tokens in the audited corpus |
| Oracle-document | Only units from the question's gold manual |
| Open-corpus | All units in the selected chunking condition |

The evaluator projects full unit rankings to distinct `(doc_id, page_num)`
pairs, preserving the first appearance. Recall@5 and Recall@10 are the
fractions of gold pages found in the first five or ten distinct pages, averaged
over evaluated questions. Each scored question has one gold page, so these
are also hit rates. MRR is the mean reciprocal rank of the first gold page
over the complete distinct-page ranking, with zero for a miss. This projection
keeps multiple chunks from one page from occupying multiple page cutoffs.

## Reproduce the experiments

Run from the repository root with the parsed corpus available under
`data/processed/`. See the [root README](../README.md) for data preparation
and [DECISIONS.md](../DECISIONS.md) for retrieval eligibility and chunk budgets.
The experimental environment used Python 3.12 on Apple Silicon CPU,
NumPy 2.5.5, PyTorch 2.15.0, Transformers 4.57.1, and Hugging Face Hub 0.36.2.
The required package ranges are drawn from `requirements-task3.txt`.

```sh
python3.12 -m venv .venv-m1
.venv-m1/bin/python -m pip install +  'numpy>=1.26,<3' 'torch>=2.6,<3' +  'transformers==4.57.1' 'huggingface-hub>=0.34,<1.0'
export BGE_REVISION=5c38ec7c405ec4b44b94cc5a9bb96e735b38267a
export HF_HOME="$PWD/.venv-m1/hf-cache"
```

On a network-enabled machine, populate the cache once. The shared chunker
resolves the model's default tokenizer independently of the pinned encoder.
The second tokenizer load below populates that cache entry for offline use.

```sh
.venv-m1/bin/python - <<'PY'
import os
from transformers import AutoModel, AutoTokenizer
from corpus import TOKENIZER

revision = os.environ["BGE_REVISION"]
AutoTokenizer.from_pretrained(TOKENIZER, revision=revision)
AutoTokenizer.from_pretrained(TOKENIZER)
AutoModel.from_pretrained(TOKENIZER, revision=revision)
PY
```

Run the tokenizer audit in the same environment and cache. It compares
untruncated token IDs including special tokens across all shared chunks.
Repeat it if the corpus, tokenizer cache, or dependencies change.

```sh
HF_HUB_OFFLINE=1 .venv-m1/bin/python - <<'PY'
import os
from transformers import AutoTokenizer
import corpus

shared = corpus._tokenizer()
pinned = AutoTokenizer.from_pretrained(
    corpus.TOKENIZER, revision=os.environ["BGE_REVISION"], local_files_only=True
)
units = corpus.load_units(unit="para512")
assert units
options = dict(add_special_tokens=True, truncation=False, verbose=False)
mismatches, over_limit = [], []
longest = 0
for start in range(0, len(units), 64):
    batch = units[start:start + 64]
    texts = [unit.text for unit in batch]
    shared_ids = shared(texts, **options)["input_ids"]
    pinned_ids = pinned(texts, **options)["input_ids"]
    for unit, a, b in zip(batch, shared_ids, pinned_ids):
        longest = max(longest, len(a), len(b))
        if a != b:
            mismatches.append(unit.unit_id)
        if max(len(a), len(b)) > corpus.TARGET_TOKENS:
            over_limit.append(unit.unit_id)
print(len(units), "chunks;", longest, "max tokens")
print("Token ID mismatches:", mismatches, "Over-limit chunks:", over_limit)
assert not mismatches and not over_limit
PY
```

Run all four conditions offline. Each oracle-document run builds the index
if needed. Its open-corpus counterpart reuses the same index. Both runs load
the corpus to validate the cache. `HF_HUB_OFFLINE=1` also covers the shared
tokenizer, while `--local-only` applies to M1's encoder. Use fresh output
directories if you need to preserve a prior run.

```sh
(
  set -e
  export HF_HUB_OFFLINE=1
  for unit in page para512; do
    for regime in oracle-document open-corpus; do
      time .venv-m1/bin/python run_dense.py \
        --unit "$unit" --regime "$regime" --revision "$BGE_REVISION" \
        --device cpu --batch-size 16 \
        --index "artifacts/m1-${unit}-${BGE_REVISION}.npz" \
        --output-dir "results/retrieval/m1-${unit}-${regime}" --local-only
    done
  done
)
```

Measured CPU times in that order were 1:43.42, 0:15.52, 2:46.82, and
0:40.52, about 5:06 total excluding setup and downloads. CPU is sufficient.
An allocated GPU with a CUDA-enabled PyTorch build can use `--device cuda`.
Timing depends on hardware, batch size, and whether indexes already exist.

## Actual M1 results

| Chunking | Regime | Recall@5 | Recall@10 | MRR | Questions |
| --- | --- | ---: | ---: | ---: | ---: |
| Page | Oracle-document | 88.54% | 93.54% | 0.7374 | 480 |
| Page | Open-corpus | 71.67% | 79.79% | 0.6000 | 480 |
| Para512 | Oracle-document | 90.63% | 95.63% | 0.7726 | 480 |
| Para512 | Open-corpus | 75.21% | 83.75% | 0.6405 | 480 |

Para512 scored higher on all three metrics in both regimes. Its Recall@5
gain was 2.08 percentage points in oracle-document and 3.54 in open-corpus,
using unrounded values. Both chunking conditions scored lower in open-corpus
than in oracle-document. Chunking changes passage boundaries, candidate
counts, and truncation exposure together, so this comparison cannot isolate
the contribution of each change.

## Outputs and fusion handoff

Each run writes three files:

- `aggregate.json` contains a list of run summaries with method, regime,
  unit, evaluated and skipped counts, skip reasons, Recall@1/3/5/10, MRR,
  and MRR@10. The para512 open-corpus row has `n_evaluated: 480`,
  `recall_at_5: 0.7520833333333333`, and `mrr: 0.6404760024166088`.
- `per_question.jsonl` contains evaluated and skipped question rows. An
  evaluated row for `apple_watch_Q001` in para512 open-corpus has
  `doc: "apple_watch"`, `gold_pages: [["apple_watch", 1]]`,
  `status: "evaluated"`, `first_relevant_page_rank: 1`,
  `recall_at_5: 1.0`, and `reciprocal_rank: 1.0`. Skipped rows carry
  `status: "skipped"` and a `skip_reason`.
- `predictions.jsonl` contains one complete ranking per eligible question.
  This excerpt from the same question preserves the actual first hit. Both
  ranked arrays are shortened here for readability.

```json
{
  "question_id": "apple_watch_Q001",
  "method": "dense",
  "regime": "open-corpus",
  "unit": "para512",
  "ranking_complete": true,
  "ranked_unit_ids": ["apple_watch:p1:c0"],
  "ranked_chunks": [
    {
      "unit_id": "apple_watch:p1:c0",
      "doc_id": "apple_watch",
      "page_num": 1,
      "extraction": "pymupdf4llm",
      "rank": 1,
      "score": 0.7494739294052124
    }
  ]
}
```

When fusing saved rankings, join BM25 and dense rows by `(question_id, unit, regime)`. Check that
the question IDs and chunk definitions agree, then fuse the ordered lists
by unit ID. For rank fusion, use list positions rather than comparing BM25
and cosine scores directly. Python callers can also use
`DenseRetriever.retrieve(..., top_k=k)`, which returns ranked `Unit`
objects through the same contract as BM25. Keep `ranked_chunks` for
similarity scores and provenance in twin-manual analysis.

For a compact transfer, retain complete ID lists but omit redundant scored
provenance. For example, with `jq` installed:

```sh
jq -c '{question_id, method, unit, regime, ranking_complete, ranked_unit_ids}' \
  results/retrieval/m1-para512-open-corpus/predictions.jsonl \
  > m1-para512-open-corpus-ranks.jsonl
```

The full predictions total about 439 MB. The embedding indexes are rebuildable.
Keep both outside Git along with environments and model caches. Share full
files through team storage when scores and provenance are needed. The
reproduction commands regenerate missing indexes and predictions from the
parsed corpus and checkpoint. Commit only the lightweight aggregate and
per-question reports alongside code and tests.

## Validation and project files

- The offline suite passed 305 tests. M1 coverage includes deterministic ties,
  oracle filtering, cache reuse, rejection after corpus text changes, and
  integration with the shared evaluator using a real benchmark question and
  a fake encoder.
- The real CPU smoke test embedded two chunks into 384-dimensional vectors,
  verified both regimes, checked cosine values to within 1e-6, and reopened a
  temporary index with zero encoding calls.
- The full tokenizer audit covered 3,040 unique chunks across 20 manuals.
  Token IDs matched on every chunk, the maximum was 512, and zero chunks
  exceeded the limit. A warning about 550 tokens came from measuring source
  text before splitting. The final chunks passed the length check.
- All four full runs completed. Each used the same 480 eligible question IDs.
  The open-corpus runs reused the two cached indexes. Ranking IDs, candidate
  coverage, scores, and provenance were checked against the indexes, and the
  aggregates were recomputed from the per-question reports.
- The M1-H integration test exercises the CLI and the shared evaluator in
  both regimes with an offline test encoder.

## M1-H hybrid retrieval

M1-H ranks the same units with BM25 and BGE, then sums
`1 / (k + rank)` across the two rankings. Ranks start at one, both
retrievers have equal weight, and `k` defaults to 60. It fuses complete
unit rankings and breaks exact ties in corpus order. The shared evaluator
then collapses the fused ranking to distinct pages.

Use the M1 environment and checkpoint from the reproduction instructions
above, with the BM25 dependencies from `requirements-task3.txt` and NLTK's
`punkt_tab` data available. This example reuses the Page dense index when
its corpus and encoder settings match.

```sh
.venv-m1/bin/python run_hybrid.py \
  --unit page --regime open-corpus --revision "$BGE_REVISION" \
  --index "artifacts/m1-page-${BGE_REVISION}.npz" \
  --output-dir results/retrieval/m1-h-page-open-corpus --rrf-k 60
```

The runner writes `predictions.jsonl`, `per_question.jsonl`, and
`aggregate.json` with the method `m1-h`. Use `--unit para512` with the
matching dense index to evaluate chunks, or `--regime oracle-document` to
restrict both rankers to the gold manual.

### M1-H results

All four runs used equal-weight RRF with `k=60` and scored the same 480
questions on the local processed corpus. The Para512 index contained 3,072
chunks, with a maximum length of 512 tokens. Compare these results with
standalone BM25 and dense runs using the same corpus snapshot.

| Unit | Regime | Recall@5 | Recall@10 | MRR |
| --- | --- | ---: | ---: | ---: |
| Page | [Open-corpus](../results/retrieval/m1-h-page-open-corpus/aggregate.json) | 76.04% | 82.71% | 0.6524 |
| Page | [Oracle-document](../results/retrieval/m1-h-page-oracle-document/aggregate.json) | 90.00% | 96.25% | 0.7822 |
| Para512 | [Open-corpus](../results/retrieval/m1-h-para512-open-corpus/aggregate.json) | 79.79% | 85.83% | 0.6876 |
| Para512 | [Oracle-document](../results/retrieval/m1-h-para512-oracle-document/aggregate.json) | 90.21% | 95.42% | 0.7977 |

Para512 improved all three open-corpus metrics. In oracle-document mode,
Para512 improved Recall@5 and MRR, while Page had higher Recall@10.

### Twin-manual confusion analysis

Open-corpus retrieval has to pick the right manual before it can pick the right
page, and the manuals most easily confused are the ones that describe the same
thing. Two pairs, chosen on orthogonal axes:

| Target → competitor | Similar how |
| --- | --- |
| Bosch oven → Electrolux oven | Same appliance, different brand |
| Miele dishwasher → Miele heat pump dryer | Same brand, different appliance |

Neither competitor contributes a single scored question, so a competitor page in
a ranking is always a false positive and nothing has to be disentangled. Each row
below covers the 30 scored questions of the target manual.

The column that matters is **twin above gold**: how often the competitor is
ranked ahead of the page that actually holds the answer. A competitor merely
*appearing* in the top five is common and usually harmless.

| Method | Unit | Twin in top 5 | Gold in top 5 | Twin above gold | Twin in top 5, gold missed |
| --- | --- | ---: | ---: | ---: | ---: |
| M1 dense | Page | 21/30 | 23/30 | **9/30** | 4/30 |
| M1-H | Page | 15/30 | 25/30 | **6/30** | 3/30 |
| M1 dense | Para512 | 17/30 | 22/30 | **8/30** | 4/30 |
| M1-H | Para512 | 15/30 | 26/30 | **5/30** | 1/30 |

Bosch oven against Electrolux oven. Adding the lexical ranking roughly halves the
harmful cases: twin-above-gold falls from 9 to 6 on Page and from 8 to 5 on
Para512. That is the expected mechanism — a bi-encoder reads two oven manuals as
nearly the same text, while BM25 catches the model number and the brand string.

The same-brand pair barely moves, 4/30 either way on both units. Shared brand
vocabulary is exactly what a lexical signal cannot disambiguate, so the hybrid's
advantage here is specific to the same-appliance, different-brand case.

### Running it on another method

`scripts/analyze_manual_confusion.py` takes saved retrieval runs and reads the
method, unit and regime from the predictions rather than inferring them from the
directory name, because the runs are not named uniformly — compare
`m2-para512-open-corpus` against `m4-partial_m3_100-hybrid`.

```sh
python scripts/analyze_manual_confusion.py \
  --run-dir results/retrieval/m1-para512-open-corpus \
  --run-dir results/retrieval/m1-h-para512-open-corpus \
  --run-dir results/retrieval/m2-para512-open-corpus \
  --run-dir results/retrieval/m4-partial_m3_100-hybrid \
  --output results/manual_confusion
```

`bash scripts/m2_m4.sh confusion` runs exactly that. It needs no GPU, but it does
need `predictions.jsonl` from each run, and **those are not committed** — only
`aggregate.json` and `per_question.jsonl` are. Run the retrieval stage in the same
job, or on the same machine, as the analysis.

Truncated rankings are handled explicitly, which is what the M4 row requires. M4
reorders a depth-50 pool, so a gold page M3 never retrieved is absent from the
ranking altogether, as is a competitor no stage surfaced. An absent page is not in
the top k, and a competitor that appears while the gold page never does counts as
outranking it. A full ranking cannot produce either case, so the M1 and M1-H
figures above are unaffected — verified by reconstructing the rankings from the
earlier M1-only analysis and re-deriving all 2,400 per-question flags, which match
exactly.

Reported MRR is **MRR@10**. A truncated ranking has no full-ranking MRR, so
MRR@10 is the only figure comparable across every method.

| Path | Role |
| --- | --- |
| `scripts/analyze_manual_confusion.py` | The analysis, for any saved retrieval run |
| `tests/test_manual_confusion.py` | Truncation semantics and input validation |
| `results/manual_confusion/` | Summary and per-question output |
| `results/m1_manual_confusion/`, `results/m1_h_manual_confusion/` | The committed M1 and M1-H output the table above reports |

### M1 and M1-H files

| Path | Role |
| --- | --- |
| `retrievers/dense.py` | BGE encoder, index persistence, exact cosine retrieval |
| `run_dense.py` | Benchmark runner and JSON/JSONL exports |
| `retrievers/hybrid.py`, `run_hybrid.py` | RRF retriever and benchmark runner |
| `tests/test_dense_retrieval.py` | Offline unit and evaluator integration tests |
| `results/retrieval/m1-*/` | Four condition directories containing evaluation outputs |
| `artifacts/m1-*.npz` | Local embedding indexes |

## M2 cross-encoder reranking

M2 reorders a first-stage ranking with a cross-encoder. A bi-encoder must
compress a passage into one vector before it sees the query; a cross-encoder
reads the pair together, so it can weigh a passage against the question being
asked. The cost is one forward pass per candidate, which is why M2 rescores a
pool rather than the whole corpus.

`--pool-size` candidates (default 50) are rescored and reordered. **The rest of
the first-stage ranking is kept in its original order rather than discarded.**
That matters for comparability: the ranking still covers every candidate, so
the shared evaluator treats it as complete and computes MRR over the full
distinct-page ranking exactly as it does for M1 and M1-H. Exact score ties fall
back to first-stage order, so runs are deterministic. In `predictions.jsonl`,
`score` is the cross-encoder logit for reranked candidates and `null` for the
untouched tail, which never entered the pool.

`--first-stage` selects what M2 reorders: `m1-h` (default) or `dense`. The
methodology reranks the stronger of the two, and which is stronger depends on
the regime — on para512, M1-H leads open-corpus Recall@5 by 4.58 points
(79.79% against 75.21%) while M1 leads oracle-document by 0.42 (90.63% against
90.21%). Report whichever you reranked. A lexical-only first stage is not
offered because the shared runner always loads the dense index.

The cross-encoder checkpoint is pinned by commit, like M1's encoder, and the
default is `BAAI/bge-reranker-base`. Use the M1 environment, with the index
from a matching dense run.

```sh
.venv-m1/bin/python run_rerank.py \
  --unit para512 --regime open-corpus --revision "$BGE_REVISION" \
  --reranker-revision "$RERANKER_REVISION" --pool-size 50 \
  --index "artifacts/m1-para512-${BGE_REVISION}.npz" \
  --output-dir results/retrieval/m2-para512-open-corpus
```

The runner writes `predictions.jsonl`, `per_question.jsonl`, and
`aggregate.json` with the method `m2`, in the same format as M1. Reranking adds
`pool_size` cross-encoder passes per question on top of first-stage retrieval,
so record wall-clock time alongside the results as the M1 runs did; the
proposal reports cost and latency next to accuracy.

M2 wraps any object exposing `retrieve(query, *, regime, doc_id=None)`, so M4
can reuse it over a contextual retriever once M3 exposes that interface.

| Path | Role |
| --- | --- |
| `retrievers/rerank.py` | Cross-encoder scorer and pool reranker |
| `run_rerank.py` | Benchmark runner for M2 |
| `tests/test_rerank.py` | Offline unit, edge-case, and CLI integration tests |

## M4 contextual retrieval with reranking

M4 is M2's cross-encoder applied to M3's candidates. Because M3 is a frozen
100-chunk pilot rather than a live retriever, M4 reorders the top-50 candidates
M3 saved for each question instead of re-running contextual retrieval. That is
deliberate: it measures the gain from reranking M3's own pool, with M3's
descriptions, encoder and chunk budget exactly as published, and it needs no GPU
or re-embedding.

`retrievers/frozen.py` holds the adapter. `FrozenRanking` replays a recorded
ranking through the same `retrieve(query, *, regime, doc_id=None, top_k=None)`
contract the live retrievers use, so `RerankRetriever` composes over it
unchanged. Lookup is by question text, which the contract passes through and
which is unique across the benchmark's 700 questions. The regime is fixed by
the saved run and checked on every call, so an open-corpus ranking cannot be
scored as oracle-document.

`--source-method` selects which of M3's nine conditions to rerank. The default
is `partial_m3_100-hybrid`, M3's strongest. Reranking `original-hybrid` as well
isolates what reranking adds on top of contextual descriptions from what it adds
on top of the unmodified corpus, which is the comparison M4 exists to make.

```sh
.venv-m1/bin/python run_m4.py \
  --candidates m3_pilot/results/top50_candidates.jsonl.gz \
  --source-method partial_m3_100-hybrid \
  --reranker-revision "$RERANKER_REVISION" \
  --output-dir results/retrieval/m4-para512-open-corpus
```

Two limits follow from reranking a saved pool, and both are properties of the
pilot rather than of the code.

The ranking is **incomplete**: fifty candidates, not the whole corpus. The
evaluator records that and reports Recall@1/3/5/10 and MRR@10, but not MRR over
a complete ranking. M3's own tables report full-ranking MRR, so compare M4
against them on Recall and on MRR@10, never against their `mrr` column. Every
saved pool holds between 22 and 50 distinct pages, comfortably above the ten the
evaluator needs for all four cutoffs.

Reranking also **cannot recover a gold page M3 ranked below fifty**. M4's
ceiling is M3's Recall@50, so a flat result means the pool was already ordered
well, not that the cross-encoder failed.

| Path | Role |
| --- | --- |
| `retrievers/frozen.py` | Replays a saved ranking as a first stage |
| `run_m4.py` | Benchmark runner for M4 |
| `tests/test_m4.py` | Adapter, loader, and CLI tests |

### Validation

The pipeline was checked against M3's own published numbers by replaying its
saved `partial_m3_100-hybrid` ranking through the adapter, the reranker and the
shared evaluator with a scorer that cannot change the order. All 480 questions
reproduced M3's figures exactly, which confirms that unit ids resolve correctly,
the ranking survives the adapter unchanged, the page projection matches M3's
own, and the question population is identical.

| Metric | M4 identity replay | M3 published |
| --- | ---: | ---: |
| Recall@1 | 0.593750 | 0.593750 |
| Recall@5 | 0.787500 | 0.787500 |
| Recall@10 | 0.847917 | 0.847917 |

MRR@10 from the replay is 0.6765 against M3's full-ranking MRR of 0.6835. The
two are not meant to agree: truncating at ten can only lower a reciprocal rank,
because a gold page found below rank ten contributes zero instead of its
reciprocal. Any M4 run should be compared against M3 on Recall and MRR@10.

## Answer quality for the retrieval methods

Retrieval gives the Recall@5 column. The ROUGE-L, Token F1 and judge Pass%
columns need generated answers, and `run_m2_m4_answers.py` produces them for
M1, M1-H, M2, M3 and M4 in one process. All five are included because answer
quality is the point of varying retrieval: scoring only the reranking
conditions would compare them to the baselines and to nothing else.

None of them needs a new answer pipeline. `run_baselines.run_experiment` accepts any
object with the shared retrieve contract, and `evaluate_baselines` iterates the
condition registry, so both slot in by registration. Generator, prompt, context
packing, checkpointing, judge and scoring are the baselines' own, which is what
makes the numbers comparable to B0/B1/B2.

Three details are worth knowing before reading a result from it.

**Every stage runs in one process.** `evaluate_baselines` reads the registry at
call time, so a separate process would not see M2 or M4 at all. That is the whole
reason this driver exists rather than a sequence of command-line calls.

**Generation replays the saved rankings** written by `run_rerank.py` and
`run_m4.py` instead of retrieving again. Each answer is then grounded in exactly
the ranking that was scored, and nothing but the generator occupies the GPU.

**Both conditions are scored on the `common` population only** — the 480
full-answerable questions. That is precisely the set the retrieval runners rank,
so the reports are complete rather than partial, and `--allow-incomplete` is
never needed. The driver refuses to run if the saved rankings cover a different
set. `evaluate_baselines.COMMON_ONLY` holds the conditions scored this way; B2
was already one of them, for the same reason.

Pass% applies the explicit-refusal correction imported from
`scripts/postprocess_judge_refusals.py`, so it means what it means for the
baselines. `answer_scores` reproduces the published B1-open numbers exactly
(ROUGE-L 0.375790, Token F1 0.347467, corrected pass rate 71.875%).

```sh
bash scripts/m2_m4.sh prepare     # caches every pinned checkpoint; needs network
bash scripts/m2_m4.sh retrieval   # no GPU needed; gives Recall@5
bash scripts/m2_m4.sh generate    # GPU: Qwen3-8B BF16, ~16 GB of weights
bash scripts/m2_m4.sh evaluate    # no GPU; ROUGE-L and Token F1
bash scripts/m2_m4.sh calibrate   # GPU; check counts.failed is zero
bash scripts/m2_m4.sh judge       # GPU; Pass%
bash scripts/m2_m4.sh report      # prints the rows, on the shared 50 and all 480
```

On a Slurm cluster submit `scripts/pace_m2_m4.sbatch <stage>` with the account,
partition and GPU supplied at submission time. Run `prepare` first on a
node with network access, sharing `HF_HOME` with the compute node:
`prepare_baselines.py` fetches the generator and the NLTK resources but not
the retrieval checkpoints, so an offline compute node would fail at the
retrieval stage rather than here. On Colab use
`notebooks/run_m2_m4.ipynb`, which calls the same stages.

| Path | Role |
| --- | --- |
| `run_m2_m4_answers.py` | Registration, replay, generation, scoring, reporting for M1, M1-H, M2, M3 and M4 |
| `run_m3_export.py` | M3's published pool as an evaluator run |
| `scripts/m2_m4.sh` | Stage runner, sharing the Task 3 environment |
| `scripts/prepare_m2_m4.py` | Caches the encoder and cross-encoder checkpoints |
| `scripts/pace_m2_m4.sbatch` | Slurm wrapper for one stage |
| `notebooks/run_m2_m4.ipynb` | Colab path through the same stages |
| `tests/test_m2_m4_answers.py` | Registration, replay and reporting tests |

### Generation protocol

`configs/baselines.json` is used unchanged: Qwen3-8B, BF16, greedy, seed 42,
`max_new_tokens` 256, a 6144-token context budget inside an 8192-token input
budget. This matches B0/B1/B2, which are the only other conditions with answer
metrics, so M2 and M4 are directly comparable to them.

`shared_eval50/README.txt` pins a different generator configuration — NF4 double
quantization in FP16, chosen for a T4 — and asks that BF16 results be labeled if
used instead. Label them. No M-method has published answer metrics under either
configuration yet, so the comparison that exists is against the BF16 baselines;
switching to NF4 would make M2 and M4 comparable to nothing.

## Per-query latency

Every runner now times its own queries, so the accuracy–cost comparison can be
read off the same `aggregate.json` as the accuracy. `latency_ms` reports `n`,
`mean`, `median`, `p95` and `total_s`, and the run's `device` sits beside it,
without which the numbers mean nothing.

The timer wraps the whole first stage plus any reranking, since what matters is
what a query costs end to end. It excludes index building and model loading,
which are paid once, and it measures one query at a time with no batching, which
is the serving case rather than the benchmark case. The distribution is reported
rather than a mean alone: reranking adds a fixed cost per candidate, so its tail
is what decides whether it is affordable.

A run is timed or it is not — `latency_summary` returns `None` unless every
evaluated question carries a measurement, so a partially timed run cannot be
quoted as if it were complete. Runs saved before this existed report `None`.

Two caveats travel with the numbers, recorded in the aggregate itself rather than
left to a footnote:

- **M4** replays its first stage from disk, so its `latency_ms` is the reranking
  only and understates the true per-query cost by whatever M3's retrieval costs.
  Its aggregate carries `latency_excludes: "replayed first stage"`.
- **M3** as exported is a pure replay, so its timings measure a dictionary lookup
  and say nothing about serving cost at all. Its aggregate carries
  `latency_excludes: "all retrieval; this is a replay"` and `device: "none"`.

For a defensible M4 cost figure, add M3's measured retrieval time to M4's
reranking time. For a defensible M3 figure, the contextual index has to be built
and queried directly.

## Per-category retrieval scores

The benchmark balances seven categories at 100 questions each, so which method
wins is a question about category and not only about the mean. Each aggregate row
now carries `by_category` with `n`, Recall@1/5/10 and MRR@10 per category,
computed over evaluated questions only. The Unanswerable category has no gold
page and is skipped, so it never appears — six categories are reported.

The answer evaluator already emitted `by_category` for lexical scores and
abstention; this closes the same gap on the retrieval side.

## M3 as an evaluator run

M3's pilot published candidate pools, not a run directory, so M3 had no
`predictions.jsonl` — which is what the answer driver replays and what the
twin-manual analysis reads. `run_m3_export.py` writes one. No model and no GPU:
the saved order is exported unchanged.

```sh
python run_m3_export.py \
  --candidates m3_pilot/results/top50_candidates.jsonl.gz \
  --output-dir results/retrieval/m3-partial_m3_100-hybrid
```

The export reproduces M3's published figures exactly, which is what shows the
unit ids resolve and the order survives:

| Metric | Exported | M3 published |
| --- | ---: | ---: |
| Recall@1 | 0.593750 | 0.593750 |
| Recall@5 | 0.787500 | 0.787500 |
| Recall@10 | 0.847917 | 0.847917 |

MRR@10 is 0.676496 against M3's full-ranking MRR of 0.683519. Those are not meant
to agree — truncating at ten can only lower a reciprocal rank — so compare M3 and
M4 on Recall and MRR@10.

This is also the control M4 is measured against: M4 reranks exactly the pool this
exports, so the pair isolates what the cross-encoder adds.

## Saved rankings are not committed

`predictions.jsonl` is excluded from the repository. A depth-50 pool is about 4 MB
per run and a complete ranking over the 3,040 para512 units is roughly sixty times
that, so the rankings are regenerated rather than stored. `aggregate.json` and
`per_question.jsonl` are kept.

This matters for anyone reproducing a result: the answer driver and the
twin-manual analysis both read `predictions.jsonl`, so the retrieval stage has to
run first, on the same machine. `bash scripts/m2_m4.sh full` does that in one job,
which is why it is the recommended entry point.
