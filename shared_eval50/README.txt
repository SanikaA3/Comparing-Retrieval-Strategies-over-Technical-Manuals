Shared 50-question answer-quality evaluation (v1)

All methods (M1, M1-H, M2, M3) must use EXACTLY the IDs in question_ids.txt.
The CSV provides IDs, manual IDs, and questions only; no reference answers.
Use the original dataset's reference answers only for evaluation, never as input
to answer generation or as a way to choose evidence.

Sampling: the 480 common answerable questions cover 16 manuals, 30 questions each.
The searchable corpus still contains all 20 manuals / 3,040 chunks. Four manuals
have no questions in this common eligible population, although they remain searchable.
We select 3 questions per eligible manual and one additional question from each
of 2 manuals, giving 50 total. Hash ranking with seed 42 fixes all choices.
See sample_manifest.json for the exact algorithm and checksums. Selection does
not use performance, retrieval hits, generated answers, or which answers exist.

Use this SAME subset for every column of the main comparison table:
page-level Recall@5, mean ROUGE-L F1, mean Token F1, corrected judge Pass (%).
Do not put 480-question R@5 alongside 50-question answer metrics without labeling
the populations separately. Caption: 'Exploratory comparison on the same 50
answerable questions sampled from the 480-question evaluation set.'

M1 = original Dense; M1-H = original BM25+Dense RRF; M3 = Dense with descriptions
on 100/3,040 chunks. Retrieval unit is para512, collapsed to distinct pages.
Evidence for answering is the top 5 distinct ORIGINAL pages (no descriptions),
with the original baseline prompt and 6144 context-token / 8192 input-token budgets.
M3's 100 annotated chunks and these 50 evaluated questions are DIFFERENT quantities.

Pinned generator and judge: Qwen/Qwen3-8B, revision
b968826d9c46dd6066d109eabc6255188de91218, greedy, seed 42 for generation,
enable_thinking=False, max_new_tokens=256; NF4 double quantization / FP16 on T4.
ROUGE-L uses stemming. Token F1 is the existing project's set-based whitespace
metric, not an alternative token-count metric. Pass is judge score >=4/5 with
the existing explicit-refusal correction. Keep raw scores. Incomplete/invalid
judgments are not zeros and do not produce a completed Pass result.
These automated scores are provisional and not independently validated accuracy.
For a fully controlled comparison, match runtime precision and these settings;
older BF16 results should be labeled if used instead of rerunning with NF4.

If you already evaluated all 480 questions, filter per-question records by these
IDs and recompute averages using only these 50. Do not rerun completed inference
unnecessarily. filter_eval50.py can extract a single method's JSONL/JSONL.GZ file:
  python filter_eval50.py input.jsonl output_50.jsonl
It rejects missing/duplicate sample IDs and does not fabricate metrics.
For M2, keep the same IDs and evaluation settings; only the retrieval/reranking
method should differ. This package does not claim M2 has been evaluated.

This small sample is suitable for a pilot presentation, not a conclusive ranking.
One changed pass/fail or retrieval hit changes a 50-question percentage by 2 points.
Retain the full 480-question retrieval results separately.
