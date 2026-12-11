# Twin-manual confusion in open-corpus technical QA

The [final full-rank analysis](full_rank_final/README.md) supersedes the
earlier depth-limited comparison below for reporting full MRR and WAG.

[Final comparison tables](final_tables.md) include all per-pair and pooled
results, successive-method deltas, and the M4 control comparison.

## Cohort and measures

Each condition uses the same 90 answerable questions, 30 per direction:
Bosch → Electrolux, Makita → Hilti, and Ford → Tesla. The reverse directions
lack reliable gold-page annotations. All 20 manuals remain candidates, with
2,055 Page units and 3,040 Para512 units.

- **Recall@5, MRR, and MRR@10** use distinct pages, deduplicated by
  (manual ID, page number) in first-appearance order. MRR@10 assigns zero
  reciprocal rank when the gold page is absent from the first ten pages.
- **Wrong@5** measures competing-manual presence among the first five raw
  chunks or distinct pages. **Wrong@5 + Gold Miss** requires competitor
  presence and gold absence within the same five entries. A gold chunk
  matches the annotated manual ID and page number.
- **Wrong Above Gold (WAG)** compares the earliest competing page to the gold
  page. For **M4 pool WAG**, a competing page in the pool outranks gold absent
  from the pool. An absent competitor contributes no event. The tables omit
  WAG deltas between complete-order and pool-only conditions.

The audit recalculated scores from the saved rankings for nine conditions
and verified agreement with the saved question-level scores. It checked the
same 90 IDs per condition and confirmed that raw chunk and distinct-page
cutoffs agree for every Page-chunked question. M2 preserves the top-50
candidate set and the order of the untouched M1-H tail. M3 preserves the
saved contextual hybrid order. M4 and its control each preserve the candidate
set from their corresponding M3 pool.

## Paper-ready interpretation

Cross-encoder reranking substantially improved retrieval on the matched
twin-manual cohort. Relative to M1-H, M2 increased pooled distinct-page
Recall@5 by 12.22 percentage points for Page and 17.78 points for Para512,
while reducing the distinct-page Wrong@5 + Gold Miss rate by 11.11 and
12.22 points, respectively. The largest recall gains occurred for
Makita → Hilti. Competitor presence alone was a weaker indicator of failure.
For example, Ford → Tesla competitors remained in 66.67% of M2 Para512
distinct-page top fives even though gold-page Recall@5 reached 100%.

With cross-encoder settings held fixed, M4 and the original-hybrid control
tied on pooled Recall@5 (95.56%) and all Wrong rates. Contextual candidate
selection increased MRR@10 from 0.8187 to 0.8257, with the difference
concentrated in the Makita → Hilti pair. These results support a strong
reranking gain on this cohort and a modest gain in early gold-page rank
from the contextual candidate policy.

## Scope and limitations

- **M3 is a partial Para512 pilot.** It added prefixes to 100 of 3,040 chunks
  (3.29%, five per manual). The contextual condition also shortened some
  source bodies. M4's original-hybrid control measures the combined effect
  of that indexing policy. A reranked matched-body control would be needed
  to isolate the prefixes. Both M4 conditions score original chunk text
  with the cross-encoder.
- **M3's saved predictions are truncated, but its original scoring was
  complete.** The full gold-page ranks and MRR come from the original pilot
  metrics. Its saved candidate prefix plus the full gold ranks determine
  WAG for all 90 questions.
- **Both M4 conditions end at 50 chunks.** They cannot recover a gold page
  outside the candidate pool, and their full MRR is unavailable. Use
  distinct-page MRR@10 for comparisons involving M4. M3 and M4 have no saved
  Page conditions.
- **Successive-method deltas are descriptive.** M2 includes reranking and
  M3 is a first-stage condition. Their difference mixes two changes.
  This evaluation covers three directional pairs and measures retrieval.

## Reproduction and commit scope

The [report script](../../scripts/report_twin_retrieval.py) reads the saved
predictions and metric rows without loading a model. Run it from the
repository root with these artifacts available:

```sh
python -m scripts.report_twin_retrieval \
  --output results/twin_manual_matched90/final_tables.md
```

Recommended commit contents on this branch:

- This report, its final tables, the earlier matched-run comparison, and
  each condition's `aggregate.json`, `per_question.jsonl`, and `run_config.json`.
- `scripts/report_twin_retrieval.py`, `scripts/run_twin_retrieval.py`,
  `retrievers/frozen.py`, `run_m3_export.py`, `run_m4.py`,
  `tests/test_m4.py`, and the relevant changes to `retrievers/README.md`.
- Include the two compact M4 reranked heads for final recovery. Keep the
  full-corpus predictions and complete regenerated rankings in artifact
  storage. The M3 replay is reconstructible from the committed pilot pool.
  Keep environments, caches, indexes, the local `AGENTS.md`, and the
  duplicate README out of this commit.
