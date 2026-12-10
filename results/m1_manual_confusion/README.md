# Open-corpus twin-manual retrieval

Each condition uses the same 30 retrieval-eligible questions per target manual. The scored directions are:

- Oven: `bosch_oven` → `electrolux_oven`.
- Drill: `makita_drill` → `hilti_hammer` (rotary hammer).
- Car: `ford_mach_e` → `tesla_model_s`.

Electrolux and Hilti have `scoring="none"`. Tesla has `scoring="answers_only"` because its page labels do not align with the parsed manual. All three remain open-corpus candidates.

Recall@5, MRR, and Wrong Above Gold use distinct-page ranks. Pages
are deduplicated by (manual ID, page number) in first-appearance order.
Wrong@5 checks for the competitor in the first five ranked chunks or
the first five distinct pages, depending on the column. Wrong@5 + Gold
Miss requires competitor presence and gold absence within the same
five chunks or five distinct pages. A chunk is gold when its manual ID
and page number match the annotation.

- [Consolidated comparison and pooled results](consolidated.md)
- [M1 comparison](comparison.md) · [Per-question results](per_question.jsonl) · [JSON summary](summary.json)
- [M1-H comparison](../m1_h_manual_confusion/comparison.md) · [Per-question results](../m1_h_manual_confusion/per_question.jsonl) · [JSON summary](../m1_h_manual_confusion/summary.json)

The comparison uses complete open-corpus rankings for both methods.
Each method ranks the same 2,055 Page units and 3,040 Para512 units across
all 20 manuals. M1-H was rebuilt using the same dense indexes as M1,
with equal-weight BM25 and dense reciprocal rank fusion at `k=60`.
The rebuild used rank-bm25 0.2.2 and NLTK 3.10.4 (the baseline
requirements file pins NLTK 3.9.2).

Run from the repository root:

```sh
python -m scripts.analyze_m1_manual_confusion --output results/m1_manual_confusion
python -m scripts.analyze_m1_manual_confusion --method m1-h \
  --output results/m1_h_manual_confusion
python -m scripts.analyze_m1_manual_confusion --method both \
  --output results/m1_manual_confusion
```

The analysis reads `predictions.jsonl` and `per_question.jsonl` for each
method and unit under `results/retrieval/`. To regenerate predictions,
use the M1 and M1-H open-corpus runner commands in the
[retriever README](../../retrievers/README.md) with the same corpus and
dense index for each unit.

## Bosch Para512 cutoff check

The original M1 count of 17/30 used distinct pages. The later count of
15/30 used raw chunks. The saved competitor and gold hit records match
the original per-question analysis for all Bosch questions. Two questions
account for the difference. Electrolux first appears at chunk 7 and
distinct page 5 for `bosch_oven_Q018`, and at chunk 6 and distinct page 4
for `bosch_oven_Q113`. Earlier chunks from the same page collapse to one
entry, moving the first Electrolux hit inside the distinct-page cutoff.
