# M3 slide content

## Method

- Generated short descriptions for 100 chunks: five per manual, seed 42.
- Qwen3-8B generated descriptions using manual context, without evaluation questions or answers.
- Kept all 3,040 chunks searchable and evaluated the same 480 answerable questions.
- Compared original text, matched source bodies without descriptions, and descriptions plus those same bodies.

## Results

| Retriever | Original R@5 | M3 pilot R@5 | Change |
|---|---:|---:|---:|
| BM25 | 68.54% | 68.96% | +0.42 pp |
| Dense | 75.21% | 77.29% | +2.08 pp |
| Hybrid RRF | 78.54% | 78.75% | +0.21 pp |

- Dense had the largest Recall@5 increase: 361 to 371 gold-page hits.
- Dense Recall@5 was also 1.88 percentage points above the matched control.
- Hybrid retained the highest overall Recall@5.
- Dense MRR rose slightly, while Recall@1 fell slightly; not every metric improved.

Takeaway: Adding descriptions to 3.29% of chunks produced a modest retrieval improvement in this pilot.

Limit: This is a retrieval-only result from one chunk sample, not full M3 or measured answer-quality improvement.

Figure: `figures/recall_at5.png`.
