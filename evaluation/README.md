# BM25 retrieval evaluation

Run commands from the project root.

## Setup

```bash
python -m pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab
```

The parsed corpus must already exist in `data/processed/`.

## Run BM25

```bash
python -B run_bm25.py --unit page --regime oracle-document
python -B run_bm25.py --unit page --regime open-corpus
```

- Oracle-document searches only the question's correct manual.
- Open-corpus searches all 20 manuals, including scoring-excluded distractors.

Use `--unit para512` to evaluate paragraph chunks instead of pages.
This requires `transformers` and the BGE tokenizer used by `corpus.py`.

## Outputs

Each run writes to:

`results/retrieval/bm25_<regime>_<unit>/`

- `per_question.jsonl`: individual scores and exclusion reasons.
- `aggregate.json`: average Recall@1/3/5/10, MRR, and MRR@10.

Rerunning the same condition overwrites its outputs.
Use `--output-dir PATH` to choose another location.

## Evaluation conventions

- Load questions and retrieval units through `corpus.py`.
- Evaluate answerable questions with `scoring="full"`: currently 480.
- Record other questions as skipped; exclude them from metric averages.
- Match both manual ID and one-based physical PDF page number.
- Deduplicate chunks into pages, preserving first appearance.
- Recall@k uses the first k distinct pages.
- Multiple gold pages use fractional recall in the metric functions;
  the current benchmark loader supplies one gold page per question.
- MRR averages the reciprocal rank of the first relevant page.
- MRR@10 assigns zero when no relevant page appears within the first 10.
- The runner retrieves complete rankings to support unrestricted MRR.
- Aggregate scores are question-weighted.
- BM25 uses lowercase NLTK word tokenization.
- Score ties preserve input corpus order; exact agreement with the
  authors' tie ordering has not been established.

This evaluates retrieved pages, not generated answers.