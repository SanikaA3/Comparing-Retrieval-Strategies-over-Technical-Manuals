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

## Outputs and M2 handoff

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

For M2, join BM25 and dense rows by `(question_id, unit, regime)`. Check that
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
- The dense export contract is verified. M2's actual fusion consumer still
  needs an independent integration test.

| Path | Role |
| --- | --- |
| `retrievers/dense.py` | BGE encoder, index persistence, exact cosine retrieval |
| `run_dense.py` | Benchmark runner and JSON/JSONL exports |
| `tests/test_dense_retrieval.py` | Offline unit and evaluator integration tests |
| `results/retrieval/m1-*/` | Four condition directories containing evaluation outputs |
| `artifacts/m1-*.npz` | Local embedding indexes |
