# Final full-rank twin-manual analysis

- [24-row LaTeX table](twin_manual.tex)
- [Per-pair and pooled comparison](comparison.md)
- [Detailed per-question metrics](per_question.jsonl)

The comparison uses 90 matched questions, 30 each for Bosch → Electrolux,
Makita → Hilti, and Ford → Tesla. R@5, W@5, W>G, W+M and full MRR use distinct
pages, deduplicated by manual ID and page number in retrieval order. W+M
requires both conditions within the same five distinct pages. The detailed
rows also retain the corresponding raw-chunk Wrong@5 and joint metric.

## Recovery and verification

The CPU replay kept the full frozen Para512 inventory, pinned BGE revision,
original prefix/body budgets, saved 100 prefixes, original BM25 and RRF
implementation, and RRF constant 60. It reused the validated original
embedding cache and encoded only the 90 queries and 100 contextualized units.
No prefix generation or cross-encoder inference was repeated.

1. The first replay, using local NLTK 3.10.4, reproduced 29/90 contextual BM25
   heads and 31/90 contextual hybrid heads. Pinning the pilot's NLTK 3.9.2 in a
   temporary environment restored all 90 BM25 heads and 87/90 hybrid heads
   for both contextual and original variants.
2. Three Ford questions (`Q011`, `Q019`, and `Q099`) retained differences
   due to tied CPU dense scores, including chunks with identical indexed text.
   All three preserved the original dense top-50 membership. The reconciled
   replay reused the independently archived dense head order for those three
   queries and retained the disjoint CPU dense tail. Applying the original
   RRF calculation then reproduced all 90 contextual and all 90 original
   **hybrid** top-50 orders exactly, including Q099's top-50 boundary.
3. All 180 original gold-page ranks were reproduced across the two variants.
   The existing reranked heads were verified against their source pools
   before the corresponding hybrid tail was appended. The saved top-five
   metrics stayed identical for both M4 conditions. All Page chunk-level and
   distinct-page-level Wrong@5 and joint flags agree.
4. Full MRR for M4 and its control can also be verified independently from
   the historical gold-page ranks. Reordering a fixed head preserves its
   distinct-page count and membership. A gold page outside the head keeps
   its original full rank, while a gold page inside takes its new head rank.
   All recovered ranks satisfy that invariant. The full W>G order can be
   determined from the heads for this cohort because a competitor, the gold
   page, or both were present in every corresponding pool.

The recovered complete CPU tails are metric-verified reconstructions.
The original CUDA run archived only the top 50, so its entire internal
tail order cannot be checked for identity. The comparison keeps historical
M3 scoring, which agrees with the reconciled rankings on the reported metrics.

All reference-table rates and 11 of 12 displayed MRR values match. The
original oven C/M1-H entry is `.716`. Its unrounded saved MRR is
`0.7154768114750627`, which rounds directly to `.715`. Rounding via
the four-decimal display `0.7155` reproduces `.716`. The final table
rounds directly from the saved question scores.

## Findings and limitations

M2 improved pooled Recall@5 over M1-H by 12.22 points on Page and 17.78 points
on Para512. Its distinct-page W+M fell from 16.67% to 5.56% on Page and from
13.33% to 1.11% on Para512. M4 and its original-hybrid control tie on pooled
Recall@5 (95.6%) and all Wrong metrics. M4's full MRR is .827 versus .820 for
the control, with the gain on the drill pair.

M3 and M4 use the Para512 pilot, with contextual prefixes on 100 of 3,040
chunks (3.29%). Some contextualized bodies were shortened to fit the input
budget. The original-hybrid control therefore measures the combined indexing
policy, rather than isolating the prefix from body shortening. The M4
cross-encoder scores original chunk bodies and changes only the top 50.
No Page contextualization condition was run.

## Reproduce the final artifacts

Run from the repository root. The committed inputs include the frozen M3
snapshot, prefixes, candidate excerpts, original per-question gold ranks,
the two saved M4 reranked heads, and all compact evaluation results.
The baseline cohort and M1/M1-H scores come from the committed twin reports.

Use the project retrieval environment with NLTK **3.9.2** and its
`punkt_tab` data. Set `HF_HOME` to a cache containing
`BAAI/bge-small-en-v1.5` at revision
`5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`. Supply the compatible cached
original Para512 embeddings at the path below. The recovery script checks
the cache against the ordered frozen corpus and encoder settings. The
cache can be recreated with the [M1 Para512 procedure](../../../retrievers/README.md)
using the matching corpus inventory.

```sh
HF_HUB_OFFLINE=1 python -m scripts.recover_twin_rankings \
  --index artifacts/m1-para512-5c38ec7c405ec4b44b94cc5a9bb96e735b38267a.npz \
  --restore-saved-dense-head --output /tmp/twin-recovered
python -m scripts.finalize_twin_rankings --replay /tmp/twin-recovered \
  --output /tmp/twin-final
```

Choose fresh output directories. The finalizer verifies all recovered
heads and checks the reported values against the existing reference
before writing the table. No reranker or Qwen checkpoint is required
for this path because the reranked heads and contextual prefixes are
already saved.

The full M1 and M1-H Page and Para512 open-corpus
`results/retrieval/m1*-{page,para512}-open-corpus/predictions.jsonl`
rankings, M2 full rankings, and regenerated complete M3/M4 rankings stay
outside Git. The M1-H files are needed to rerun the M2 replay. The full
predictions are needed for the earlier independent ranking-level audit
in `scripts/report_twin_retrieval.py`. M3's earlier prediction export
can be reconstructed using `run_m3_export.py` or the matched runner.
The final table regeneration above uses the compact committed M1, M1-H,
and M2 evaluation rows. Keep large ranking files in local or team
artifact storage if exact rerun inputs are needed.
