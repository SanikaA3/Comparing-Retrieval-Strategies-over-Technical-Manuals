"""Query-independent, 100-chunk partial-contextualization pilot over the full corpus.

This is a retrieval-only pilot, not a completed full-corpus M3 experiment.
Run in the T4 package environment. Original source/data files are never edited.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import csv
import gzip
import json
import io
from pathlib import Path
import random
import time
from types import SimpleNamespace
import os

import numpy as np
import m3_pipeline as pipeline
from m3_common import (ROOT, append_record, atomic_json, bind_run,
    build_views, digest, file_hash, load_snapshot, lock, resume_records,
    token_count, trim_text, versions, write_jsonl)
from evaluation.retrieval import exclusion_reason, aggregate_results
from retrievers.dense import BGEEncoder, DenseRetriever, _normalize
from retrievers.bm25 import BM25Retriever

PROTOCOL = "m3-partial100-retrieval-v1"
VARIANTS = ("original", "matched100", "partial_m3_100")
RANKERS = ("bm25", "dense", "hybrid")
DISPLAY = {"original": "Original", "matched100": "Matched body (100)",
           "partial_m3_100": "Partial M3 (100)"}


def choose_chunks(units, per_manual=5, seed=42):
    """Use only corpus IDs; no question, gold page, or retrieval score enters selection."""
    groups = defaultdict(list)
    for unit in units:
        groups[unit.doc_id].append(unit)
    rng = random.Random(seed)
    selected = {}
    for doc in sorted(groups):
        candidates = sorted(groups[doc], key=lambda u: u.unit_id)
        if len(candidates) < per_manual:
            raise ValueError(f"Not enough chunks in {doc}")
        selected[doc] = rng.sample(candidates, per_manual)
    # Interleave manuals so an interrupted generation does not only cover one manual.
    return [selected[d][i] for i in range(per_manual) for d in sorted(selected)]


def partial_views(units, selected, records, tokenizer, config):
    if set(records) != {u.unit_id for u in selected}:
        raise ValueError("The pilot requires exactly the preselected descriptions")
    small, audit = build_views(selected, records, tokenizer, config)
    controls = {u.unit_id: u for u in small["matched"]}
    treatments = {u.unit_id: u for u in small["contextual"]}
    return {"original": list(units),
            "matched100": [controls.get(u.unit_id, u) for u in units],
            "partial_m3_100": [treatments.get(u.unit_id, u) for u in units]}, audit


def fusion_order(bm25_order, dense_order, k=60):
    if sorted(bm25_order) != list(range(len(dense_order))) or sorted(dense_order) != list(range(len(dense_order))):
        raise ValueError("RRF requires complete rankings over identical candidates")
    scores = np.zeros(len(dense_order), dtype=np.float64)
    contributions = 1.0 / (k + np.arange(1, len(scores) + 1))
    scores[np.asarray(bm25_order)] += contributions
    scores[np.asarray(dense_order)] += contributions
    return np.argsort(-scores, kind="stable").tolist()


def write_csv(path, rows):
    if not rows:
        raise ValueError("Cannot write an empty result table")
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def generate_descriptions(work, manifest, selected, pages):
    config = manifest["config"]
    tokenizer = pipeline.bge_tokenizer(config)
    args = SimpleNamespace(device="cuda", dtype="float16")
    generator = pipeline.make_generator(args, descriptions=True, config=config)
    by_doc = defaultdict(list)
    for page in pages:
        by_doc[page.doc_id].append(page)
    directory = work / "prefixes"
    with lock(directory):
        run_hash = bind_run(directory, {"protocol": PROTOCOL,
            "snapshot_hash": manifest["snapshot_hash"],
            "selected_ids": [u.unit_id for u in selected], "config": config,
            "prompt": pipeline.DESCRIPTION_SYSTEM, "runtime": generator.runtime_info})
        path = directory / "prefixes.jsonl"
        saved = resume_records(path, run_hash, "unit_id")
        if not set(saved) <= {u.unit_id for u in selected}:
            raise ValueError("Unexpected saved chunk")
        generation_times = []
        for unit in selected:
            if unit.unit_id in saved:
                continue
            began = time.perf_counter()
            messages, scope = pipeline.description_messages(
                unit, by_doc, manifest["manual_names"][unit.doc_id], generator)
            result = generator.generate(messages)
            raw = result["text"].strip()
            if not raw or raw == "I cannot answer this question.":
                raise RuntimeError(f"Description failed for {unit.unit_id}; rerun to retry")
            prefix = trim_text(raw, config["prefix_tokens"], lambda t: token_count(tokenizer, t)).strip()
            if not prefix:
                raise RuntimeError(f"Empty budgeted description for {unit.unit_id}")
            row = {"run_hash": run_hash, "unit_id": unit.unit_id, "doc_id": unit.doc_id,
                "page_num": unit.page_num, "source_sha256": digest(unit.text),
                "prefix": prefix, "raw_description": raw,
                "prefix_tokens": token_count(tokenizer, prefix),
                "prefix_truncated": prefix != raw, "context_scope": scope,
                "prompt_sha256": digest(messages),
                **{k: v for k, v in result.items() if k != "text"}}
            append_record(path, row)
            saved[unit.unit_id] = row
            generation_times.append(time.perf_counter() - began)
            # Discard the first timed call, which includes model loading.
            recent = generation_times[1:][-10:]
            estimate = "estimating after warm-up"
            if recent:
                eta = (len(selected)-len(saved)) * sum(recent)/len(recent)/60
                estimate = f"about {eta:.1f} min remaining for descriptions"
            print(f"Pilot prefixes {len(saved)}/{len(selected)} | {unit.unit_id} | {estimate}", flush=True)
        atomic_json(directory / "status.json", {"complete": True, "completed": len(saved),
            "target": len(selected), "run_hash": run_hash, "file_sha256": file_hash(path),
            "context_scopes": dict(Counter(r["context_scope"] for r in saved.values())),
            "runtime": generator.runtime_info, "scope": "selected chunks only, not all corpus chunks"})
    return saved


def retrieve_fast(work, manifest, units, questions, selected, records):
    config = manifest["config"]
    tokenizer = pipeline.bge_tokenizer(config)
    views, audit = partial_views(units, selected, records, tokenizer, config)
    write_jsonl(work / "token_budget_audit.jsonl", audit)
    encoder = BGEEncoder(revision=config["bge_revision"], device="cuda", batch_size=32)
    print("Encoding the full original corpus once, then only the 100 changed chunks per variant...", flush=True)
    original = DenseRetriever.load_or_build(work / "indexes/original.npz", units, encoder)
    qvectors = _normalize(encoder.encode([q["question_text"] for q in questions], query=True), len(questions))
    positions = {u.unit_id: i for i, u in enumerate(units)}
    selected_positions = [positions[u.unit_id] for u in selected]
    index = {u.unit_id: u for u in units}
    question_index = {q["question_id"]: q for q in questions}
    selected_pages = {(u.doc_id, u.page_num) for u in selected}
    results = []
    all_summaries = []
    qualitative = []
    with gzip.open(work / "top50_candidates.jsonl.gz", "wt", encoding="utf-8") as ranked_file:
        for variant in VARIANTS:
            if variant == "original":
                vectors = original.vectors
            else:
                vectors = original.vectors.copy()
                changed = [views[variant][i].text for i in selected_positions]
                vectors[selected_positions] = _normalize(encoder.encode(changed), len(changed))
            # Exactly the same vectors are reused for all untouched chunks.
            bm25 = BM25Retriever(views[variant])
            dense_scores = qvectors @ vectors.T
            for qi, q in enumerate(questions):
                dense_order = np.argsort(-dense_scores[qi], kind="stable").tolist()
                sparse_order = [positions[u.unit_id] for u in bm25.retrieve(q["question_text"], regime="open-corpus")]
                orders = {"bm25": sparse_order, "dense": dense_order,
                          "hybrid": fusion_order(sparse_order, dense_order, config["rrf_k"])}
                for ranker, order in orders.items():
                    ids = [units[i].unit_id for i in order]
                    prediction = {"question_id": q["question_id"], "method": f"{variant}-{ranker}",
                        "regime": "open-corpus", "unit": "para512", "ranking_complete": True,
                        "ranked_unit_ids": ids}
                    row = pipeline.score_prediction(prediction, question_index, index)
                    row.update(variant=variant, ranker=ranker,
                        gold_page_has_selected_chunk=(q["doc"], q["gold_page"]) in selected_pages)
                    results.append(row)
                    pages_seen, top_pages = set(), []
                    for uid in ids:
                        u = index[uid]
                        pair = (u.doc_id, u.page_num)
                        if pair not in pages_seen:
                            pages_seen.add(pair)
                            top_pages.append({"doc_id": u.doc_id, "page_num": u.page_num, "unit_id": uid})
                        if len(top_pages) == 10:
                            break
                    # Only this saved candidate excerpt is incomplete; metrics above use all candidates.
                    ranked_file.write(json.dumps({**prediction, "ranking_complete": False,
                        "ranked_unit_ids": ids[:50], "full_ranking_metrics_computed": True,
                        "top10_distinct_pages": top_pages}) + "\n")
                    if ranker == "hybrid":
                        qualitative.append({"question_id": q["question_id"], "variant": variant,
                            "question": q["question_text"], "gold_doc": q["doc"], "gold_page": q["gold_page"],
                            "recall_at_5": row["recall_at_5"], "reciprocal_rank": row["reciprocal_rank"],
                            "top5_pages": top_pages[:5]})
                if (qi+1) % 100 == 0:
                    print(f"Retrieval {variant}: {qi+1}/{len(questions)} questions", flush=True)
            all_summaries.extend(aggregate_results([r for r in results if r["variant"] == variant]))
    write_jsonl(work / "per_question_metrics.jsonl", results)
    write_jsonl(work / "hybrid_examples_all.jsonl", qualitative)
    summary = []
    for row in all_summaries:
        variant, ranker = row["method"].rsplit("-", 1)
        summary.append({"variant": variant, "ranker": ranker, "n_questions": row["n_evaluated"],
            "recall_at_1": row["recall_at_1"], "recall_at_5": row["recall_at_5"],
            "recall_at_10": row["recall_at_10"], "mrr": row["mrr"]})
    write_csv(work / "summary.csv", summary)
    atomic_json(work / "summary.json", summary)
    return results, summary, qualitative


def comparison_tables(results):
    grouped = defaultdict(dict)
    for r in results:
        grouped[(r["variant"], r["ranker"])][r["question_id"]] = r
    comparisons = []
    for ranker in RANKERS:
        for control in ("original", "matched100"):
            a, b = grouped[(control, ranker)], grouped[("partial_m3_100", ranker)]
            if set(a) != set(b):
                raise ValueError("Paired comparison question IDs differ")
            ids = sorted(a)
            samples = np.random.default_rng(42).integers(0, len(ids), size=(3000, len(ids)))
            row = {"ranker": ranker, "control": control, "treatment": "partial_m3_100", "n": len(ids)}
            for metric in ("recall_at_5", "reciprocal_rank"):
                differences = np.array([b[q][metric]-a[q][metric] for q in ids])
                lo, hi = np.quantile(differences[samples].mean(axis=1), [0.025, 0.975])
                row[metric+"_delta"] = float(differences.mean())
                row[metric+"_ci_low"] = float(lo)
                row[metric+"_ci_high"] = float(hi)
            row["r5_improved_questions"] = sum(b[q]["recall_at_5"] > a[q]["recall_at_5"] for q in ids)
            row["r5_worsened_questions"] = sum(b[q]["recall_at_5"] < a[q]["recall_at_5"] for q in ids)
            comparisons.append(row)
    return comparisons


def create_deliverables(work, manifest, units, questions, selected, records, results, summary, examples, elapsed):
    by_key = {(r["variant"], r["ranker"]): r for r in summary}
    comparisons = comparison_tables(results)
    write_csv(work / "paired_comparisons.csv", comparisons)
    selected_pages = {(u.doc_id, u.page_num) for u in selected}
    coverage = []
    for doc in sorted({u.doc_id for u in units}):
        total = sum(u.doc_id == doc for u in units)
        count = sum(u.doc_id == doc for u in selected)
        eligible = [q for q in questions if q["doc"] == doc]
        coverage.append({"doc_id": doc, "corpus_chunks": total, "selected_chunks": count,
            "selected_fraction": count/total, "eligible_questions": len(eligible),
            "questions_with_selected_chunk_on_gold_page": sum((q["doc"], q["gold_page"]) in selected_pages for q in eligible)})
    write_csv(work / "coverage_by_manual.csv", coverage)
    write_csv(work / "selected_chunks_and_descriptions.csv", [{"unit_id": u.unit_id,
        "doc_id": u.doc_id, "page_num": u.page_num, "source_text": u.text,
        "description": records[u.unit_id]["prefix"], "context_scope": records[u.unit_id]["context_scope"]} for u in selected])
    selected_question_count = sum(r["questions_with_selected_chunk_on_gold_page"] for r in coverage)
    grouped = defaultdict(dict)
    for e in examples:
        grouped[e["question_id"]][e["variant"]] = e
    chosen_examples = []
    for kind in ("improved", "worsened", "same_recall_changed_rank"):
        candidates = []
        for qid in sorted(grouped):
            a, b = grouped[qid]["original"], grouped[qid]["partial_m3_100"]
            delta = b["recall_at_5"]-a["recall_at_5"]
            match = (delta > 0 if kind == "improved" else delta < 0 if kind == "worsened"
                     else delta == 0 and a["top5_pages"] != b["top5_pages"])
            if match:
                candidates.append({"kind": kind, "before": a, "after": b})
        chosen_examples.extend(candidates[:2])
    atomic_json(work / "illustrative_examples.json", {"selection": "First two IDs per observed outcome; illustrative, not representative.", "examples": chosen_examples})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    colors = ("#64748b", "#d99024", "#168a82")
    for ax, metric, label in zip(axes, ("recall_at_5", "mrr"), ("Page Recall@5", "Page MRR")):
        x = np.arange(len(RANKERS))
        for j, variant in enumerate(VARIANTS):
            heights = [by_key[(variant, r)][metric] for r in RANKERS]
            bars = ax.bar(x+(j-1)*0.25, heights, 0.25, label=DISPLAY[variant], color=colors[j])
            ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
        ax.set_xticks(x, ["BM25", "Dense", "Hybrid"])
        ax.set_ylim(0, 1)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes[1].legend(fontsize=8, loc="lower right")
    fig.suptitle(f"Partial contextualization: {len(selected)}/{len(units)} chunks; {len(questions)} questions; full corpus")
    fig.savefig(work / "retrieval_comparison.png", dpi=200)
    fig.savefig(work / "retrieval_comparison.pdf")
    plt.close(fig)

    a, b, c = (by_key[(v, "hybrid")] for v in VARIANTS)
    percent = len(selected)/len(units)*100
    en = (f"We conducted a partial-contextualization pilot with {len(selected)} of {len(units)} chunks ({percent:.2f}%). "
        f"Five chunks per manual were sampled using seed 42, without consulting questions, gold pages, or scores. "
        f"All {len(units)} chunks from 20 manuals remained searchable. We evaluated the same {len(questions)} answerable questions in the open-corpus setting. "
        "Original preserves every chunk. Matched shortens only the selected source bodies. Partial M3 adds descriptions to those identical shortened bodies; all other chunks remain unchanged. "
        f"For hybrid retrieval, Original/Matched/Partial M3 Recall@5 was {a['recall_at_5']:.4f}/{b['recall_at_5']:.4f}/{c['recall_at_5']:.4f}, "
        f"and MRR was {a['mrr']:.4f}/{b['mrr']:.4f}/{c['mrr']:.4f}. "
        f"Partial M3 minus Matched Recall@5 was {(c['recall_at_5']-b['recall_at_5'])*100:+.2f} percentage points. "
        f"Only {selected_question_count} questions had a gold page containing a selected chunk. "
        "The experiment measures a limited-coverage intervention, not full-corpus M3. Small or zero changes do not establish that full contextual retrieval is ineffective. "
        "The description generator used the fixed Qwen3-8B checkpoint with NF4 weights and FP16 computation; BGE was unchanged. "
        "No answer generation or answer-quality judging was performed. Bootstrap intervals are exploratory and do not account for selecting different chunk samples or multiple comparisons.")
    ko = (f"전체 {len(units)}개 청크 중 {len(selected)}개({percent:.2f}%)에만 설명을 추가한 부분 적용 실험입니다. "
        "질문이나 정답을 보지 않고 seed 42로 매뉴얼마다 5개를 뽑았으며, 검색 대상은 20개 매뉴얼 전체로 유지했습니다. "
        f"동일한 정답 있는 {len(questions)}문항을 open-corpus 조건에서 평가했습니다. "
        "Original은 원문 그대로, Matched는 선택한 청크의 원문 길이만 조정한 대조군, Partial M3는 동일한 원문에 설명을 붙인 조건입니다. "
        f"Hybrid의 Original/Matched/Partial M3 Recall@5는 {a['recall_at_5']:.4f}/{b['recall_at_5']:.4f}/{c['recall_at_5']:.4f}, "
        f"MRR은 {a['mrr']:.4f}/{b['mrr']:.4f}/{c['mrr']:.4f}입니다. "
        f"Partial M3와 Matched의 Recall@5 차이는 {(c['recall_at_5']-b['recall_at_5'])*100:+.2f}%p입니다. "
        f"정답 페이지에 선택된 청크가 있는 질문은 {selected_question_count}개입니다. "
        "적용 범위가 작으므로 차이가 작거나 없어도 전체 M3가 효과 없다고 결론 내릴 수 없습니다. "
        "설명 생성에는 Qwen3-8B NF4/FP16을 사용했습니다. 이 결과는 검색 평가이며 답변 정확도나 LLM 채점 결과가 아닙니다. "
        "부트스트랩 구간은 탐색용이며 청크 표본 선택의 불확실성과 다중 비교를 반영하지 않습니다.")
    (work / "report_draft_EN_KO.txt").write_text("ENGLISH\n\n"+en+"\n\n한국어\n\n"+ko+"\n", encoding="utf-8")
    slide = (f"M3 pilot: {len(selected)}/{len(units)} chunks, all 20 manuals retained\n"
        f"Evaluation: {len(questions)} common answerable questions, open-corpus retrieval\n"
        f"Hybrid Recall@5: Original {a['recall_at_5']*100:.2f}% | Matched {b['recall_at_5']*100:.2f}% | Partial M3 {c['recall_at_5']*100:.2f}%\n"
        f"Partial M3 - Matched: {(c['recall_at_5']-b['recall_at_5'])*100:+.2f} percentage points\n"
        f"Limit: {percent:.2f}% chunk coverage; no answer-quality evaluation; not a full M3 result\n\n"
        f"M3 부분 적용: {len(units)}개 중 {len(selected)}개 청크 / 전체 매뉴얼 20개 유지\n"
        f"평가: 동일한 {len(questions)}문항의 검색 성능\n"
        f"Hybrid Recall@5: 원본 {a['recall_at_5']*100:.2f}% / 길이 대조군 {b['recall_at_5']*100:.2f}% / 부분 M3 {c['recall_at_5']*100:.2f}%\n"
        f"차이: 길이 대조군 대비 {(c['recall_at_5']-b['recall_at_5'])*100:+.2f}%p\n"
        "한계: 100개 청크만 적용한 검색 실험이며, 전체 M3 또는 답변 품질 결과가 아님\n")
    (work / "slide_notes_EN_KO.txt").write_text(slide, encoding="utf-8")
    tex = [r"\begin{tabular}{lrrr}", r"\hline", r"Setting & R@5 & R@10 & MRR \\", r"\hline"]
    for variant in VARIANTS:
        r = by_key[(variant, "hybrid")]
        tex.append(f"{DISPLAY[variant]} & {r['recall_at_5']:.4f} & {r['recall_at_10']:.4f} & {r['mrr']:.4f} " + r"\\")
    tex += [r"\hline", r"\end{tabular}", "% Partial contextualization of 100 chunks; full corpus retained; 480 questions; open-corpus hybrid retrieval."]
    (work / "hybrid_table.tex").write_text("\n".join(tex)+"\n", encoding="utf-8")
    atomic_json(work / "experiment_summary.json", {"protocol": PROTOCOL, "pilot_only": True,
        "full_corpus_chunks": len(units), "contextualized_chunks": len(selected),
        "coverage_percent": percent, "evaluation_questions": len(questions),
        "selected_gold_page_questions": selected_question_count,
        "regime": "open-corpus", "answer_quality_evaluated": False,
        "elapsed_seconds_this_invocation": elapsed, "runtime": versions()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("prepare", "prefixes", "retrieve"), required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    with lock(work):
        started = time.perf_counter()
        with redirect_stdout(io.StringIO()):
            pipeline.prepare(SimpleNamespace(work_dir=work / "inputs"))
        manifest, units, pages, all_questions = load_snapshot(work / "inputs")
        questions = [q for q in all_questions if exclusion_reason(q) is None]
        selected = choose_chunks(units)
        if len(selected) != 100 or len(questions) != 480:
            raise ValueError("Unexpected pilot population")
        bind_run(work, {"protocol": PROTOCOL, "script_sha256": file_hash(__file__),
            "snapshot_hash": manifest["snapshot_hash"], "seed": 42, "per_manual": 5,
            "selected_ids": [u.unit_id for u in selected], "question_ids": [q["question_id"] for q in questions],
            "full_candidate_corpus_retained": True})
        write_jsonl(work / "selected_chunks.jsonl", [dict(unit_id=u.unit_id, doc_id=u.doc_id, page_num=u.page_num) for u in selected])
        print(f"Pilot: {len(selected)}/{len(units)} chunks receive descriptions; all {len(units)} remain searchable; {len(questions)} questions.", flush=True)
        if args.stage == "prepare":
            return
        if args.stage == "prefixes":
            generate_descriptions(work, manifest, selected, pages)
        else:
            status = json.loads((work / "prefixes/status.json").read_text())
            path = work / "prefixes/prefixes.jsonl"
            if not status["complete"] or status["target"] != 100 or status["file_sha256"] != file_hash(path):
                raise ValueError("All 100 preselected descriptions must finish before evaluation")
            records = resume_records(path, status["run_hash"], "unit_id")
            if any(records[u.unit_id]["source_sha256"] != digest(u.text) for u in selected):
                raise ValueError("Prefix source text mismatch")
            results, summary, examples = retrieve_fast(work, manifest, units, questions, selected, records)
            create_deliverables(work, manifest, units, questions, selected, records,
                                results, summary, examples, time.perf_counter()-started)
            atomic_json(work / "completion.json", {"complete": True, "protocol": PROTOCOL,
                "scope": "100-chunk partial-contextualization retrieval pilot", "files": {
                    name: file_hash(work/name) for name in ("summary.csv", "per_question_metrics.jsonl",
                        "paired_comparisons.csv", "experiment_summary.json", "report_draft_EN_KO.txt")}})
            print("PILOT COMPLETE. Results:", work, flush=True)


if __name__ == "__main__":
    main()
