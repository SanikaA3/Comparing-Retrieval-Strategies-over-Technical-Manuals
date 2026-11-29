"""Analyze competing manuals from saved M1 or M1-H rankings."""

import argparse
import json
from pathlib import Path
from statistics import mean

import corpus
from evaluation.metrics import unique_pages
from evaluation.retrieval import exclusion_reason


COMPARISONS = {
    "primary_same_category": ("bosch_oven", "electrolux_oven"),
    "secondary_cross_category": ("miele_dishwasher", "heat_pump_dryer"),
}


def analyze(root, method="dense"):
    questions = {
        q["question_id"]: (label, competitor, q)
        for q in corpus.load_questions() if exclusion_reason(q) is None
        for label, (target, competitor) in COMPARISONS.items() if q["doc"] == target
    }
    rows = []
    for unit in ("page", "para512"):
        prefix = "m1" if method == "dense" else "m1-h"
        folder = root / f"{prefix}-{unit}-open-corpus"
        with (folder / "per_question.jsonl").open() as source:
            scored = {r["question_id"]: r for r in map(json.loads, source)}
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
                gr, cr = gold["page_rank"], other["page_rank"]
                record = scored[qid]
                assert record["status"] == "evaluated"
                assert record["gold_pages"] == [[q["doc"], q["gold_page"]]]
                assert record["first_relevant_page_rank"] == gr
                assert record["reciprocal_rank"] == 1 / gr
                flags = {"competing_above_gold": cr < gr}
                for k in (1, 5, 10):
                    flags[f"competing_top_{k}"] = cr <= k
                for k in (5, 10):
                    assert record[f"recall_at_{k}"] == (gr <= k)
                    flags[f"recall_at_{k}"] = gr <= k
                    flags[f"gold_miss_top_{k}"] = gr > k
                    flags[f"competing_present_and_gold_miss_top_{k}"] = cr <= k < gr
                rows.append({
                    "comparison": label, "unit": unit, "question_id": qid,
                    "question": q["question_text"], "target_manual": q["doc"],
                    "competing_manual": competitor, "gold_page": q["gold_page"],
                    "first_target": target, "first_competing": other, "gold": gold,
                    "reciprocal_rank": 1 / gr, **flags,
                })
        assert seen == questions.keys(), (unit, questions.keys() - seen)
    return rows


def summarize(rows):
    summaries = []
    for label, (target, competitor) in COMPARISONS.items():
        for unit in ("page", "para512"):
            group = [r for r in rows if (r["comparison"], r["unit"]) == (label, unit)]
            count = len(group)
            assert count == 30, (label, unit, count)
            rates = {}
            for field, value in group[0].items():
                if isinstance(value, bool):
                    numerator = sum(r[field] for r in group)
                    rates[field] = {
                        "numerator": numerator, "denominator": count,
                        "value": numerator / count,
                    }
            summaries.append({
                "comparison": label, "unit": unit, "target_manual": target,
                "competing_manual": competitor, "questions": count, "rates": rates,
                "mrr": {"value": mean(r["reciprocal_rank"] for r in group),
                        "denominator": count},
            })
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rankings", type=Path, default=Path("results/retrieval"))
    parser.add_argument("--method", choices=("dense", "m1-h"), default="dense")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = analyze(args.rankings, method=args.method)
    summary = summarize(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.output / "per_question.jsonl").open("w", encoding="utf-8") as output:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=output)


if __name__ == "__main__":
    main()
