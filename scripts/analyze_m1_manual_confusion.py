"""Analyze competing manuals from saved M1 or M1-H rankings."""

import argparse
import json
from pathlib import Path
from statistics import mean

import corpus
from evaluation.metrics import unique_pages
from evaluation.retrieval import exclusion_reason


COMPARISONS = {
    "oven": ("bosch_oven", "electrolux_oven"),
    "drill": ("makita_drill", "hilti_hammer"),
    "car": ("ford_mach_e", "tesla_model_s"),
}

RATE_COLUMNS = {
    "recall_at_5": "Recall@5 (page)",
    "wrong_at_5_chunk": "Wrong@5 (chunk)",
    "wrong_at_5_page": "Wrong@5 (page)",
    "wrong_above_gold": "Wrong Above Gold",
    "wrong_at_5_and_gold_miss_chunk": "Wrong@5 + Gold Miss (chunk)",
    "wrong_at_5_and_gold_miss_page": "Wrong@5 + Gold Miss (page)",
}


def twin_flags(other, gold, unit):
    if other is None or gold is None:
        return {key: None for key in RATE_COLUMNS if key != "recall_at_5"}
    flags = {"wrong_above_gold": other["page_rank"] < gold["page_rank"]}
    for level, key in (("chunk", "rank"), ("page", "page_rank")):
        flags[f"wrong_at_5_{level}"] = other[key] <= 5
        flags[f"wrong_at_5_and_gold_miss_{level}"] = other[key] <= 5 < gold[key]
    if unit == "page":
        assert other["rank"] == other["page_rank"]
        assert gold["rank"] == gold["page_rank"]
    return flags


def analyze(root, method="dense", archived_hits=None):
    archived_hits = archived_hits or {}
    questions = {
        q["question_id"]: (label, competitor, q)
        for q in corpus.load_questions() if exclusion_reason(q) is None
        for label, pair in COMPARISONS.items()
        for target, competitor in (pair, pair[::-1]) if q["doc"] == target
    }
    rows = []
    for unit in ("page", "para512"):
        prefix = "m1" if method == "dense" else "m1-h"
        folder = root / f"{prefix}-{unit}-open-corpus"
        with (folder / "per_question.jsonl").open() as source:
            scored = {r["question_id"]: r for r in map(json.loads, source)}
        if not (folder / "predictions.jsonl").is_file():
            for qid, (label, competitor, q) in questions.items():
                record = scored[qid]
                assert record["status"] == "evaluated"
                assert record["gold_pages"] == [[q["doc"], q["gold_page"]]]
                gold_rank = record["first_relevant_page_rank"]
                archived = archived_hits.get((unit, qid))
                hits = {}
                if archived and "first_competing" in archived:
                    assert archived["target_manual"] == q["doc"]
                    assert archived["competing_manual"] == competitor
                    assert archived["gold_page"] == q["gold_page"]
                    assert archived["gold"]["page_rank"] == gold_rank
                    hits = {key: archived[key] for key in ("first_target", "first_competing", "gold")}
                rows.append({
                    "comparison": label, "method": method, "unit": unit,
                    "regime": "open-corpus", "question_id": qid,
                    "question": q["question_text"], "target_manual": q["doc"],
                    "competing_manual": competitor, "gold_page": q["gold_page"],
                    "gold_page_rank": gold_rank, **hits,
                    "reciprocal_rank": record["reciprocal_rank"],
                    "recall_at_5": bool(record["recall_at_5"]),
                    **twin_flags(hits.get("first_competing"), hits.get("gold"), unit),
                    "source": "archived_twin_hits" if hits else "retrieval_evaluator",
                })
            continue
        seen = set()
        with (folder / "predictions.jsonl").open() as source:
            for prediction in map(json.loads, source):
                qid = prediction["question_id"]
                if qid not in questions:
                    continue
                assert qid not in seen
                seen.add(qid)
                label, competitor, q = questions[qid]
                assert (prediction["method"], prediction["unit"], prediction["regime"],
                        prediction["ranking_complete"]) == (method, unit, "open-corpus", True)
                hits = prediction["ranked_chunks"]
                assert [h["unit_id"] for h in hits] == prediction["ranked_unit_ids"]
                units = [corpus.Unit(h["unit_id"], h["doc_id"], h["page_num"], "",
                                     h["extraction"]) for h in hits]
                first = {}
                for hit in hits:
                    first.setdefault((hit["doc_id"], hit["page_num"]), hit)
                pages = unique_pages(units)

                def find(predicate):
                    return next(({**first[page], "page_rank": rank}
                                 for rank, page in enumerate(pages, 1)
                                 if predicate(page)), None)

                target = find(lambda page: page[0] == q["doc"])
                other = find(lambda page: page[0] == competitor)
                gold = find(lambda page: page == (q["doc"], q["gold_page"]))
                assert target and other and gold
                gr = gold["page_rank"]
                record = scored[qid]
                assert record["status"] == "evaluated"
                assert record["gold_pages"] == [[q["doc"], q["gold_page"]]]
                assert record["first_relevant_page_rank"] == gr
                assert record["reciprocal_rank"] == 1 / gr
                assert record["recall_at_5"] == (gr <= 5)
                rows.append({
                    "comparison": label, "method": method, "unit": unit,
                    "regime": "open-corpus", "question_id": qid,
                    "question": q["question_text"], "target_manual": q["doc"],
                    "competing_manual": competitor, "gold_page": q["gold_page"],
                    "first_target": target, "first_competing": other, "gold": gold,
                    "gold_page_rank": gr, "reciprocal_rank": 1 / gr,
                    "recall_at_5": gr <= 5, **twin_flags(other, gold, unit),
                    "source": "complete_ranking",
                })
        assert seen == questions.keys(), (unit, questions.keys() - seen)
    return rows


def summarize(rows, *, pooled=False):
    summaries = []
    directions = [(label, target, competitor) for label, pair in COMPARISONS.items()
                  for target, competitor in (pair, pair[::-1])]
    if pooled:
        directions = [("All pairs", None, None)]
    for label, target, competitor in directions:
        for unit in ("page", "para512"):
            group = [r for r in rows if r["unit"] == unit
                     and (pooled or r["target_manual"] == target)]
            count = len(group)
            if not count:
                continue
            rates = {}
            for field in RATE_COLUMNS:
                values = [r[field] for r in group if r[field] is not None]
                rates[field] = {
                    "numerator": sum(values) if values else None,
                    "denominator": len(values),
                    "value": mean(values) if values else None,
                }
            summaries.append({
                "comparison": label, "method": group[0]["method"],
                "unit": unit, "target_manual": target,
                "competing_manual": competitor, "questions": count, "rates": rates,
                "mrr": {"value": mean(r["reciprocal_rank"] for r in group),
                        "denominator": count},
            })
    return summaries


def format_table(summary):
    columns = ["Pair", "Method", "Units", "Questions", "MRR", *RATE_COLUMNS.values()]
    lines = ["| " + " | ".join(columns) + " |",
             "| " + " | ".join(["---"] * 3 + ["---:"] * (len(columns) - 3)) + " |"]
    for row in summary:
        delta = row["method"] == "delta"
        method = {"dense": "M1", "m1-h": "M1-H", "delta": "M1-H − M1"}[row["method"]]
        mrr = row["mrr"]["value"]
        cells = [row["comparison"], method, row["unit"], str(row["questions"]),
                 f"{mrr:+.4f}" if delta else f"{mrr:.4f}"]
        for key in RATE_COLUMNS:
            value = row["rates"][key]["value"]
            cells.append("—" if value is None else
                         f"{100 * value:+.2f} pp" if delta else f"{value:.2%}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def compare(dense, hybrid):
    for left, right in zip(dense, hybrid, strict=True):
        for key in ("comparison", "unit", "target_manual", "questions"):
            assert left[key] == right[key]
        yield left
        yield right
        yield {
            **left, "method": "delta",
            "mrr": {"value": right["mrr"]["value"] - left["mrr"]["value"]},
            "rates": {
                key: {"value": right["rates"][key]["value"] - left["rates"][key]["value"]}
                for key in RATE_COLUMNS
            },
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rankings", type=Path, default=Path("results/retrieval"))
    parser.add_argument("--method", choices=("dense", "m1-h", "both"), default="dense")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archived-hits", type=Path,
                        help="Prior per-question twin results from the same method")
    args = parser.parse_args()
    if args.method == "both":
        if args.archived_hits:
            parser.error("--method both requires complete rankings for both methods")
        dense = analyze(args.rankings)
        hybrid = analyze(args.rankings, method="m1-h")
        def question_keys(rows):
            return {(r["question_id"], r["unit"], r["gold_page"]) for r in rows}
        assert question_keys(dense) == question_keys(hybrid)
        pairs = list(compare(summarize(dense), summarize(hybrid)))
        pooled = list(compare(summarize(dense, pooled=True), summarize(hybrid, pooled=True)))
        args.output.mkdir(parents=True, exist_ok=True)
        report = (
            "# Open-corpus twin-manual comparison\n\n"
            "Deltas are M1-H minus M1 in percentage points for rates and absolute units for MRR.\n\n"
            "## By pair\n\n" + format_table(pairs) +
            "\n## Pooled across pairs\n\n" + format_table(pooled)
        )
        (args.output / "consolidated.md").write_text(report, encoding="utf-8")
        return
    archived_hits = {}
    if args.archived_hits:
        with args.archived_hits.open() as source:
            for row in map(json.loads, source):
                if row.get("method", args.method) != args.method:
                    raise ValueError("Archived hits must come from the requested method")
                archived_hits[row["unit"], row["question_id"]] = row
    rows = analyze(args.rankings, method=args.method, archived_hits=archived_hits)
    summary = summarize(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "comparison.md").write_text(format_table(summary), encoding="utf-8")
    with (args.output / "per_question.jsonl").open("w", encoding="utf-8") as output:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=output)


if __name__ == "__main__":
    main()
