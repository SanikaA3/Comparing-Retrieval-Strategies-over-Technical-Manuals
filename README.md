# Comparing-Retrieval-Strategies-over-Technical-Manuals

**Task 3 ready-to-run extension:** start with [START_HERE_ZH.md](START_HERE_ZH.md).
It adds B0/B1/B2 answer generation, GPU configuration, resumable checkpoints,
common-population evaluation and result summaries. Current scored retrieval
population is 480 answerable questions; 560 below includes 80 unanswerable
questions that do not enter Recall/MRR. Main answer evaluation uses 595 questions.

Technical manuals often contain important instructions, troubleshooting procedures, and other types of information needed to operate complex products or systems. However, prior studies show that users struggle to navigate and find the information they need in manuals especially when dealing with specialized terminology \citep{novick-ward-2006-manual}. Large Language Models provide a way to interact with these types of documents, but they rely on limited information encoded within their model parameters potentially leading to incomplete or inaccurate responses. Retrieval-Augmented Generation (RAG) addresses this by gathering relevant information from an external document collection which it then provides to the LLM as context before it generates its response \citep{lewis-etal-2020-retrieval}.

The effectiveness of a RAG system depends on how well its retrieval component finds the relevant information. Sparse methods such as BM25 rank passages by lexical overlap with the query which suits things like model numbers and error codes found in manuals \citep{robertson-zaragoza-2009-bm25}. Dense retrieval encodes queries and chunks as vector embeddings and retrieves content using semantic similarity which helps when a question is worded differently from the manual \citep{karpukhin-etal-2020-dense}, and the two can be combined through rank fusion \citep{cormack-etal-2009-rrf}. Cross encoder reranking adds a second retrieval stage where the initially retrieved passages are reevaluated based on how relevant they are to the query thus allowing the most relevant passages to be prioritized \citep{nogueira-cho-2019-passage}. Contextual retrieval instead adds document specific context to each individual chunk before retrieval helping preserve information that might have been lost when long documents are divided into smaller sections \citep{conti-etal-2025-context, anthropic-2024-contextual}. 

Each of these different retrieval strategies may have different levels of effectiveness when applied to technical manuals where exact terminology, long documents, and chunk boundaries all affect retrieval. Thus, we study them on TechManualQA-700 \citep{duricic-2025-techmanualqa}, a benchmark of questions over technical manuals. We keep the underlying language model the same while comparing the retrieval approaches and baselines where we evaluate their impact on retrieval quality and answer quality.

## Data pipeline

Four scripts, run in order. Each is idempotent and caches its output.

```bash
pip install -r requirements.txt
python fetch_manuals.py    # PDFs      -> data/raw/,       manifest.json
python parse_manuals.py    # page text -> data/processed/, parse_stats.json
python verify_parse.py     # corpus vs gold labels -> reports/parse_verification.md
python audit_corpus.py     # internal invariants of the corpus and units
```

`manuals.json` is the registry: one entry per manual with its source URL, the
minimum page count implied by the benchmark's gold labels, and its scoring
eligibility. `corpus.py` is the only module later stages import.

**Sourcing.** Vendor URLs serve whatever revision is current, and a revised
manual shifts every page number, which would silently invalidate the gold page
labels. `fetch_manuals.py` therefore prefers an Internet Archive snapshot taken
before the dataset's release (2025-10-22) and falls back to the live URL. Parser
versions are pinned in `requirements.txt` to those in the dataset authors'
lockfile, and `data/processed/` follows their path convention so their
`retrieval_benchmark.py` can be run against this corpus unmodified.

**One deliberate deviation.** The authors drop any page `pymupdf4llm` renders
empty. On 20 pages across 6 manuals that discards text PyMuPDF extracts fine --
`dyson_v12` page 7 alone holds 2110 characters and is the gold page for 4 scored
questions. Those pages are recovered by raw text extraction and tagged
`extraction: "raw_fallback"`. The change is strictly additive: it adds reachable
pages and never shifts a page number. Filter to `extraction == "pymupdf4llm"` to
reproduce the authors' corpus exactly. Recovering them raised verification from
94.1% to 95.4% and moved `dyson_v12` from fail to pass.

**Verification.** `verify_parse.py` checks that every gold page is present, that
blank-page ratio and tokens per page clear the authors' own thresholds, and that
each gold answer snippet is found on its gold page. The snippet check is scored
only on rows the benchmark flags `passed_strict_check` *and* that have a gold
page -- 307 rows across the scoring-eligible manuals, since all unanswerable
rows pass that flag trivially. Result: **293/307 = 95.4%**.

**Retrieval units.** `corpus.load_units(unit=...)` provides two:

| unit | count | over 512 tokens | corpus tokens truncated |
|---|---|---|---|
| `page` | 2055 | 537 (26.1%) | 30.8% |
| `para512` | 3040 | 0 (0.0%) | 0.0% |

`page` is the benchmark's own unit, used to reproduce their numbers. `para512`
packs a page's blocks into units of at most 512 tokens -- the limit of
`bge-small-en-v1.5` -- returning a page verbatim when it already fits, so it
changes only the pages that would otherwise be truncated. Oversized markdown
tables are split row-wise with the header repeated in every piece; a table
pymupdf4llm has flattened into a single row falls back to splitting on sentence
ends, then `<br>`, then whitespace. Either way a unit belongs to exactly one
page, so page provenance is exact.

`audit_corpus.py` checks the invariants this relies on: unit ids unique, every
unit mapped to an existing page, every page yielding at least one unit, every
unit within budget, pages within budget passing through unchanged, and no
character lost. Documented exceptions live in `manuals.json`.

**Scoring eligibility** (`scoring` in `manuals.json`):

| mode | manuals | questions | reason |
|---|---|---|---|
| `full` | 16 | 560 | retrieval and answer metrics |
| `answers_only` | 1 | 35 | Tesla: correct manual, reflowed pagination |
| `none` | 3 | 105 | Electrolux, Miele dryer, Hilti: wrong document or edition |

Retrieval metrics use 560 questions; answer metrics use 595. Per-manual reasons
are recorded in `manuals.json`.
