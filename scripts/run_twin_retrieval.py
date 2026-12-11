"""Replay the saved first stages for the matched, open-corpus twin experiments."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

import corpus
from evaluation.metrics import score_ranking
from evaluation.retrieval import exclusion_reason, gold_pages, validate_prediction
from retrievers.frozen import FrozenRanking
from retrievers.rerank import MODEL, CrossEncoderScorer, RerankRetriever
from run_dense import rank_question
from run_m4 import export_run, load_candidates, load_replay_units
from scripts.analyze_m1_manual_confusion import COMPARISONS, RATE_COLUMNS, twin_flags


ROOT = Path("m3_pilot/results")
REVISION = "2cfc18c9415c912f9d8155881c133215df768a70"
POOL_SIZE = 50
CONDITIONS = (
    ("m3-para512", "m3", "para512", "partial_m3_100-hybrid"),
    ("m2-page", "m2", "page", "m1-h"),
    ("m2-para512", "m2", "para512", "m1-h"),
    ("m4-para512", "m4", "para512", "partial_m3_100-hybrid"),
    ("m4-para512-control", "m4-control", "para512", "original-hybrid"),
)


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        yield from map(json.loads, source)


def matched_questions():
    questions = {q["question_id"]: q for q in corpus.load_questions()}
    expected = {target: (pair, twin) for pair, (target, twin) in COMPARISONS.items()}
    cohorts = []
    for folder in ("m1_manual_confusion", "m1_h_manual_confusion"):
        for unit in ("page", "para512"):
            ids = set()
            for row in read_jsonl(Path("results", folder, "per_question.jsonl")):
                if row["unit"] != unit:
                    continue
                qid = row["question_id"]
                q = questions[qid]
                pair, twin = expected[q["doc"]]
                if (qid in ids or exclusion_reason(q) is not None
                        or (row["comparison"], row["target_manual"], row["competing_manual"],
                            row["gold_page"]) != (pair, q["doc"], twin, q["gold_page"])):
                    raise ValueError(f"Invalid saved cohort row for {qid}")
                ids.add(qid)
            cohorts.append(ids)
    if any(ids != cohorts[0] for ids in cohorts):
        raise ValueError("Saved M1 and M1-H cohorts disagree")
    if Counter(questions[qid]["doc"] for qid in cohorts[0]) != dict.fromkeys(expected, 30):
        raise ValueError("Expected 30 matched questions for each of the three pairs")
    return {qid: questions[qid] for qid in sorted(cohorts[0])}


def load_m2_rankings(path, unit, questions, inventory):
    rankings = {}
    for row in read_jsonl(path):
        qid = row["question_id"]
        if qid not in questions:
            continue
        ids = row["ranked_unit_ids"]
        if (qid in rankings or
                (row["method"], row["regime"], row["unit"], row["ranking_complete"])
                != ("m1-h", "open-corpus", unit, True)
                or len(ids) != len(inventory) or set(ids) != inventory.keys()):
            raise ValueError(f"Invalid complete M1-H {unit} ranking for {qid}")
        rankings[qid] = ids
    if rankings.keys() != questions.keys():
        raise ValueError(f"Missing matched questions in {path}")
    return rankings


def twin_metrics(prediction, q, scored, gold_full_rank):
    pair, twin = next((pair, twin) for pair, (target, twin) in COMPARISONS.items()
                      if target == q["doc"])
    first = {}
    for hit in prediction["ranked_chunks"]:
        key = (hit["doc_id"], hit["page_num"])
        if key not in first:
            first[key] = {**hit, "page_rank": len(first) + 1}
    other = next((hit for (doc, _), hit in first.items() if doc == twin), None)
    gold = first.get((q["doc"], q["gold_page"]))
    absent = {"rank": float("inf"), "page_rank": float("inf")}
    flags = twin_flags(other or absent, gold or absent, prediction["unit"])
    scope = "full"
    if not prediction["ranking_complete"]:
        scope = "saved_pool"
        if gold_full_rank is not None:
            scope = "full_from_pilot"
            if other is None and gold_full_rank > len(first):
                flags["wrong_above_gold"] = None
    return {
        **scored, "comparison": pair, "target_manual": q["doc"],
        "competing_manual": twin, "gold_page": q["gold_page"],
        "first_competing": other, "gold": gold, "wrong_above_gold_scope": scope,
        **flags,
    }


def run_condition(condition, questions, scorer, output):
    name, method, unit, source_method = condition
    regime = "open-corpus"
    units_path = ROOT / "inputs" / ("pages.jsonl" if unit == "page" else "units.jsonl")
    units = load_replay_units(unit, units_path)
    inventory = {u.unit_id: u for u in units}
    pilot_metrics = {}
    if method == "m2":
        source = Path(f"results/retrieval/m1-h-{unit}-open-corpus/predictions.jsonl")
        rankings = load_m2_rankings(source, unit, questions, inventory)
        depth = None
    else:
        source = ROOT / "top50_candidates.jsonl.gz"
        saved, saved_regime, saved_unit, depth = load_candidates(source, source_method)
        if (saved_regime, saved_unit, depth) != (regime, unit, POOL_SIZE):
            raise ValueError(f"Unexpected saved candidate metadata for {name}")
        rankings = {qid: saved[qid] for qid in questions}
        if method == "m3":
            pilot_metrics = {
                r["question_id"]: r for r in read_jsonl(ROOT / "per_question_metrics.jsonl")
                if r["method"] == source_method and r["question_id"] in questions
            }
            if pilot_metrics.keys() != questions.keys():
                raise ValueError("Missing matched M3 pilot metrics")
    by_query = {q["question_text"]: rankings[qid] for qid, q in questions.items()}
    if len(by_query) != len(questions):
        raise ValueError("Replay requires unique question texts")
    replay = FrozenRanking(by_query, units, regime=regime)
    retriever = replay if method == "m3" else RerankRetriever(replay, scorer, pool_size=POOL_SIZE)
    predictions, rows = [], []
    for i, (qid, q) in enumerate(questions.items(), 1):
        pred = rank_question(retriever, q, regime=regime, unit=unit, top_k=depth, method=method)
        ids, original = pred["ranked_unit_ids"], rankings[qid]
        if set(ids[:POOL_SIZE]) != set(original[:POOL_SIZE]) or ids[POOL_SIZE:] != original[POOL_SIZE:]:
            raise ValueError(f"Replay changed the candidate pool or untouched tail for {qid}")
        _, ranked = validate_prediction(pred, questions, inventory)
        scored = score_ranking(ranked, gold_pages(q), ranking_complete=pred["ranking_complete"])
        full_rank = None
        if method == "m3":
            saved = pilot_metrics[qid]
            if ids != original or saved["gold_pages"] != [list(p) for p in sorted(gold_pages(q))]:
                raise ValueError(f"M3 replay differs from pilot for {qid}")
            for key in ("recall_at_1", "recall_at_3", "recall_at_5", "recall_at_10",
                        "reciprocal_rank_at_10"):
                if scored[key] != saved[key]:
                    raise ValueError(f"M3 pilot {key} differs for {qid}")
            full_rank = saved["first_relevant_page_rank"]
            scored["first_relevant_page_rank"] = full_rank
            scored["reciprocal_rank"] = saved["reciprocal_rank"]
        predictions.append(pred)
        rows.append(twin_metrics(pred, q, {
            **scored, "question_id": qid, "doc": q["doc"], "method": method,
            "regime": regime, "unit": unit, "ranking_complete": pred["ranking_complete"],
            "gold_pages": sorted(gold_pages(q)), "condition": name,
        }, full_rank))
        if i % 15 == 0:
            print(f"{name}: {i}/{len(questions)}", flush=True)
    if {r["question_id"] for r in rows} != questions.keys() or len(rows) != 90:
        raise ValueError(f"Incomplete matched results for {name}")
    output.mkdir()
    export_run(output, predictions, rows)
    (output / "run_config.json").write_text(json.dumps({
        "condition": name, "source_method": source_method, "source_rankings": str(source),
        "source_units": str(units_path), "candidate_inventory_size": len(inventory),
        "questions": len(questions), "ranking_complete": depth is None,
        "reranker": None if method == "m3" else {
            "model": MODEL, "revision": REVISION, "pool_size": POOL_SIZE,
            "device": scorer.device, "batch_size": scorer.batch_size,
            "max_length": scorer.settings["max_length"], "input": "original_body",
        },
        "full_metric_source": str(ROOT / "per_question_metrics.jsonl") if method == "m3" else None,
    }, indent=2) + "\n", encoding="utf-8")
    return rows


def write_comparison(output, groups):
    headers = ["Condition", "Pair", "Questions", "MRR (full)", "MRR@10", *RATE_COLUMNS.values()]
    lines = [
        "# Matched twin-manual retrieval",
        "",
        "M4 Wrong Above Gold is within the saved pool. M4 has no full-ranking MRR.",
        "M3 full MRR comes from the original pilot metrics.",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---", "---"] + ["---:"] * (len(headers) - 2)) + " |",
    ]
    for name, rows in groups:
        for pair in (*COMPARISONS, "All"):
            group = [r for r in rows if pair == "All" or r["comparison"] == pair]
            cells = [name, pair, str(len(group))]
            for key in ("reciprocal_rank", "reciprocal_rank_at_10", *RATE_COLUMNS):
                values = [r[key] for r in group]
                fmt = ".4f" if key.startswith("reciprocal") else ".2%"
                cells.append("—" if None in values else format(mean(values), fmt))
            lines.append("| " + " | ".join(cells) + " |")
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    questions = matched_questions()
    scorer = CrossEncoderScorer(revision=REVISION, device=args.device,
                                batch_size=args.batch_size, local_only=True)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    groups = []
    for condition in CONDITIONS:
        name = condition[0]
        groups.append((name, run_condition(condition, questions, scorer, args.output_dir / name)))
    write_comparison(args.output_dir, groups)


if __name__ == "__main__":
    main()
