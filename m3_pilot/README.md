# M3 contextual retrieval: 100-chunk pilot

This folder contains the executed M3 pilot, its saved outputs, and reproducible source. It is an additive directory for the `m3-contextual-retrieval` branch; it does not replace the repository's baseline or M1 modules.

**Status:** 100 descriptions completed; all nine retrieval conditions evaluated on 480 common answerable questions. This is a retrieval-only pilot, not full-corpus contextualization, answer-quality evaluation, M2, or M4.

## Results at a glance

| Retriever | Original R@5 | Matched-control R@5 | M3 pilot R@5 | M3 minus original |
|---|---:|---:|---:|---:|
| BM25 | 68.54% | 68.33% | 68.96% | +0.42 pp |
| Dense | 75.21% | 75.42% | 77.29% | +2.08 pp |
| Hybrid RRF | 78.54% | 78.33% | 78.75% | +0.21 pp |

![Recall at five across the nine pilot conditions](figures/recall_at5.png)

Dense retrieval had 361 gold-page hits in its original top-five results and 371 with M3. This is a net increase of ten: eleven questions improved and one worsened. Against the matched control, Dense R@5 increased by 1.875 percentage points (displayed as 1.88). Dense MRR increased from 0.6405 to 0.6436, while Recall@1 decreased from 53.96% to 53.75%. The improvement was not uniform across metrics.

These original baselines were evaluated inside the same pilot run. Do not substitute older M1 or baseline tables without checking corpus, tokenization, question population, and scoring settings.

## Experimental design

- Full search corpus: 20 manuals, 2,055 pages, 3,040 `para512` chunks.
- Evaluation: the same 480 answerable questions eligible for page-level retrieval scoring in all nine conditions; open-corpus search.
- Selection: five chunks per manual, seed 42; no questions, gold pages, or retrieval outcomes used to select chunks.
- Description coverage: 100/3,040 = 3.29%. The other 2,940 chunks stay unchanged.
- Description model: pinned Qwen3-8B, NF4 weights and FP16 computation on a Tesla T4. Greedy generation, up to 96 new tokens; retained prefix budget 64 BGE tokens. Inputs use manual text only. Long manuals use bounded front-matter/page-window context; each description records its context scope.
- Dense encoder: pinned `BAAI/bge-small-en-v1.5`; exact revision is in `results/inputs/snapshot.json`.
- Representations: original text; matched body for the selected 100 chunks; description plus that same body for M3. Body budget 444 tokens, total encoder input at most 512 tokens including special tokens.
- Ranking: BM25, Dense, and Hybrid RRF with k=60. Scores are page-level Recall@1/5/10 and MRR after collapsing repeated chunks from the same page.

`matched100` isolates the comparison from source-body shortening. Source bodies already within budget need not change. `partial_m3_100` prepends descriptions to the same matched bodies. All three representations retain all 3,040 candidate chunks.

## Inspect or verify without a GPU

From this directory, with Python 3.10 or newer:

```bash
python review_results.py
```

This uses only the Python standard library. It checks frozen source/input hashes, seed-42 selection, 100 descriptions, identical question populations, nine condition summaries, recorded gold-page ranks, and saved top-page/top-50 candidates. It does not download a model or regenerate predictions.

To regenerate the supplied figure and audit:

```bash
python -m pip install matplotlib==3.9.2
python review_results.py --plot --write-audit
```

`review_results.py` sets `MPLBACKEND=Agg` before importing Matplotlib. The initial Colab run completed retrieval and saved its metrics but failed when importing Matplotlib because Colab's inline backend leaked into the isolated environment. The supplied figures were reconstructed locally from those saved metrics; no new inference was performed. `validation/saved_artifact_audit.json` records this artifact check, not a new end-to-end GPU run.

## Important files

| File | Purpose |
|---|---|
| `results/summary.csv`, `summary.json` | Full nine-condition metrics |
| `results/per_question_metrics.jsonl` | 4,320 per-question records; metrics came from full rankings |
| `results/paired_comparisons.csv` | Paired differences, changed-question counts, exploratory bootstrap intervals |
| `results/selected_chunks_and_descriptions.csv` | The 100 selected source passages and descriptions |
| `results/coverage_by_manual.csv` | Coverage and selected-gold-page counts |
| `results/top50_candidates.jsonl.gz` | Candidate IDs for M4; also contains top-ten distinct page excerpts |
| `results/inputs/` | Frozen units, pages, questions, and input/source hashes |
| `results/prefixes/` | Completed generated descriptions and runtime metadata |
| `results/token_budget_audit.jsonl` | Selected chunks' original/body/prefix/indexed token counts |
| `results/attention_execution_patch.json` | T4 memory-recovery provenance |
| `source/` | Exact experimental code for inspection |
| `run_frozen.py` | Launcher that restores and runs the frozen source tree |
| `reproduction/` | Frozen source/dependency/data archive, provenance, and resume notebook |
| `figures/` | PNG and PDF derived from saved results |

## Recompute retrieval or start another run

Use a Linux/Colab CUDA GPU environment and Python 3.11. Reviewing the saved results does not require this setup. Run the commands below from this folder in the intended Python environment:

```bash
python run_frozen.py --extract-only
python -m pip install -r .frozen_runtime/M3_T4_20261129/requirements-m3-colab.txt matplotlib==3.9.2
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

Model/tokenizer downloads require network access. For description generation, use a T4 or newer CUDA GPU with at least 13 GiB; exact practical memory requirements depend on the environment. The launcher uses query-blocked SDPA and sets the noninteractive Matplotlib backend before child processes start.

To reproduce retrieval using the **already generated** descriptions:

```bash
python -c "import shutil; shutil.copytree('results', 'runs/retrieval_recheck')"
python run_frozen.py --stage retrieve --work-dir runs/retrieval_recheck
```

The copy command intentionally refuses to overwrite an existing destination. Select a new destination if it already exists. Retrieval recomputation loads the BGE encoder; it does not regenerate the 100 Qwen descriptions. Floating-point differences across environments may affect ties.

For a **new description-generation run**, use a separate work directory:

```bash
python run_frozen.py --stage check --work-dir runs/new_pilot
python run_frozen.py --stage prepare --work-dir runs/new_pilot
python run_frozen.py --stage prefixes --work-dir runs/new_pilot
python run_frozen.py --stage retrieve --work-dir runs/new_pilot
```

Do not expect byte-identical regenerated descriptions: the published run retained 43 descriptions from before the T4 memory interruption and generated 57 with query-blocked SDPA. The block size was 256 query rows; full keys/values, masks, model, prompts, and token budgets were retained. A fresh run applies the patch throughout. The per-description metadata identifies the execution used.

The experimental modules retain their exact hashes. The frozen archive contains the original code/data dependencies; extracting it into `.frozen_runtime/` avoids silently using a changed `main` branch. GPU/model caches and the original dense embedding cache are omitted from this upload; they are regenerated when needed. The archive may contain earlier upstream result files: only this folder's top-level `results/` contains the published M3 pilot outputs.

`reproduction/M3_Fast100_Resume_Agg.ipynb` is an alternative for the original Drive workflow. Put that notebook and `M3_Colab_T4_Package_20261129.zip` in `MyDrive/NLP_Project`, and point `WORK` at the existing Fast100 run. It expects saved descriptions to exist. The notebook differs from the earlier resume notebook only in setting `MPLBACKEND=Agg`; its embedded experimental scripts are unchanged. It will recompute retrieval. Use the CLI above for a fresh run.

## M4 handoff

The 100 descriptions and top-50 candidate IDs are already available. Obtain the same cross-encoder model, revision, input formatting, truncation rules, and settings used for M2, then rerank the M3 candidates. Compare with original candidates reranked under those same settings.

`top50_candidates.jsonl.gz` contains 4,320 rows: three corpus variants x three rankers x 480 questions. Filter by `method`, such as `partial_m3_100-dense` or `partial_m3_100-hybrid`, matching M2's first-stage retriever. Resolve `ranked_unit_ids` through `inputs/units.jsonl`; rebuild contextual text using the frozen `partial_views`/`build_views` code and saved prefixes so body/prefix truncation is identical. Keep the distinction between 50 **chunks** and five distinct **pages**. Record whether the reranker reads contextual or original text. Saved candidates are excerpts, so full-ranking MRR cannot be reconstructed from the 50 IDs alone.

No M2/M4 implementation or score is claimed here. If only these 100 chunks receive descriptions in M4, describe it as a partial-contextualization M4 pilot too.

## Limits

This is one sampled intervention, not full-corpus M3. No M3 answer generation, LLM judging, or dedicated twin-manual confusion analysis is reported. Bootstrap intervals resample questions only and do not include chunk-selection uncertainty or multiple-comparison correction. Treat the findings as pilot evidence. More coverage, repeated samples, and answer-quality evaluation are needed for broader conclusions.
