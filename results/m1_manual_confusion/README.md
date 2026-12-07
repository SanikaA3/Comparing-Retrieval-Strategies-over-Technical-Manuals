# M1 open-corpus manual confusion

These are directional, proposal-motivated comparisons. The primary same-category comparison
is Bosch oven questions against Electrolux oven results. The secondary,
exploratory comparison is Miele dishwasher questions against Miele dryer
results, a cross-category related-appliance comparison. Each target contributes
30 eligible questions per chunking condition. The competing manuals have
`scoring="none"` and remain in the open corpus as distractors. Reverse
directions therefore have no scored questions.

For each complete saved ranking, collapse hits to distinct (manual, page)
pairs in order of first appearance, matching the retrieval evaluator. Presence
means the first competing page appears within the cutoff. Above gold means the
first competing page has a smaller rank than the gold page anywhere in the
ranking. A gold miss means the gold page is outside the cutoff. Overlap counts
questions satisfying both presence and miss at the same cutoff. All fractions
below are counts over the full 30-question group.

Competing-manual presence can coexist with successful gold-page retrieval,
as the dishwasher example below shows. Even when presence overlaps a gold
miss, the ranking alone cannot establish that the competing page caused the
miss. An answer-generation error requires separate evidence about which
passages reached the generator and what it actually answered.

| Comparison | Units | Competing top 1 | Top 5 | Top 10 | Above gold | Recall@5 | Recall@10 | MRR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bosch → Electrolux | Page | 3/30 | 21/30 | 25/30 | 9/30 | 23/30 | 24/30 | 0.5740 |
| Bosch → Electrolux | Para512 | 3/30 | 17/30 | 24/30 | 8/30 | 22/30 | 25/30 | 0.6224 |
| Dishwasher → dryer | Page | 2/30 | 11/30 | 16/30 | 4/30 | 23/30 | 29/30 | 0.6276 |
| Dishwasher → dryer | Para512 | 2/30 | 10/30 | 16/30 | 4/30 | 23/30 | 29/30 | 0.6249 |

| Comparison | Units | Gold miss @5 | Presence + miss @5 | Gold miss @10 | Presence + miss @10 |
| --- | --- | ---: | ---: | ---: | ---: |
| Bosch → Electrolux | Page | 7/30 | 4/30 | 6/30 | 4/30 |
| Bosch → Electrolux | Para512 | 8/30 | 4/30 | 5/30 | 2/30 |
| Dishwasher → dryer | Page | 7/30 | 3/30 | 1/30 | 0/30 |
| Dishwasher → dryer | Para512 | 7/30 | 2/30 | 1/30 | 0/30 |

## Combined exploratory overview

The 60 questions per condition span two different manual relationships.
Competing top-five presence fell in both comparisons with Para512. In the
primary comparison, above-gold cases fell by one and top-ten presence plus
miss fell by two, while Recall@5 fell by one hit and Recall@10 rose by one.
In the secondary comparison, above-gold counts and both recall values stayed
the same. The results show that these competing manuals sometimes rank above
valid evidence. They provide limited support for the proposal's hypothesis
and leave open whether similar manuals are more distracting than other
manuals. The chunking comparison does not isolate a causal mechanism.

## Examples from the saved rankings

Ranks are distinct-page ranks, shown as Page → Para512.

| Benchmark question | Gold page and rank | First competing page and rank | Outcome |
| --- | --- | --- | --- |
| `bosch_oven_Q036` — What is the model number of the oven described in this manual? | Bosch p.1, 86 → 100 | Electrolux p.1, 1 → 1 | Competing manual ranked first and gold missed top ten in both |
| `bosch_oven_Q075` — What kind of baking tins are best for absorbing heat? | Bosch p.6, 27 → 9 | Electrolux p.24, 2 → 3 | Para512 recovered gold in the top ten while the competitor still ranked higher |
| `miele_dishwasher_Q037` — According to which standard does Miele advise reading and following the installation and safety instructions? | Dishwasher p.6, 1 → 1 | Dryer p.63, 2 → 2 | Successful first-place retrieval despite competing presence |

## Validation and scope

`summary.json` contains separate results for each comparison and condition.
`per_question.jsonl` contains 120 rows with question text, gold page, first
target and competing hits, page and unit ranks, extraction method, scores,
and metric flags. The script checks that all target IDs are present once per
condition and that the gold ranks, Recall@5, Recall@10, and reciprocal ranks
agree with the saved evaluator records. Reproduce from the repository root:

```sh
# The script was generalised to any method and renamed; this run used the
# M1-only predecessor, which produced identical figures.
python scripts/analyze_manual_confusion.py --run-dir results/retrieval/m1-page-open-corpus --run-dir results/retrieval/m1-para512-open-corpus --output results/m1_manual_confusion
```

Saved BM25 evaluator reports provide gold ranks but lack complete rankings.
The archived B1 generation predictions carry a limited page-only context
ranking, so they are insufficient for the requested complete comparison.
To connect these M1 retrieval outcomes to answer errors, join future M1
generations by question and condition, check which passages actually reached
the generator, and verify whether incorrect model-specific claims match
those passages. Comparing generation with and without the competing passage
under the same prompt and model would test its effect more directly.
