"""Audit saved rankings and write the consolidated matched twin-manual tables."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

from scripts.analyze_m1_manual_confusion import COMPARISONS, RATE_COLUMNS
from scripts.run_twin_retrieval import CONDITIONS, ROOT, matched_questions, read_jsonl

FIELDS = ("reciprocal_rank", "reciprocal_rank_at_10", *RATE_COLUMNS)
HEADERS = ("MRR (full)", "MRR@10", *RATE_COLUMNS.values())
PAIRS = {"oven": "Bosch → Electrolux", "drill": "Makita → Hilti", "car": "Ford → Tesla"}
LABELS = {
    "m1": "M1", "m1-h": "M1-H", "m2": "M2", "m3": "M3",
    "m4": "M4 (pool WAG)", "m4-control": "M4 original-hybrid control (pool WAG)",
}


def audit(method, unit, predictions, metrics, questions, inventory, pilot):
    saved_rows = [r for r in read_jsonl(metrics)
                  if r["question_id"] in questions and r["unit"] == unit]
    saved = {r["question_id"]: r for r in saved_rows}
    complete = method in {"m1", "m1-h", "m2"}
    rows = {}
    for pred in read_jsonl(predictions):
        qid = pred["question_id"]
        if qid not in questions:
            continue
        key = method, unit, qid
        q, prior = questions[qid], saved[qid]
        pair, competitor = next((pair, twin) for pair, (target, twin) in COMPARISONS.items()
                                if target == q["doc"])
        gold = q["doc"], q["gold_page"]
        expected_method = "dense" if method == "m1" else method
        assert (pred["method"], pred["unit"], pred["regime"], pred["ranking_complete"]) == (
            expected_method, unit, "open-corpus", complete
        ), key
        assert (prior["target_manual"], prior["gold_page"], prior["comparison"],
                prior["competing_manual"]) == (*gold, pair, competitor), key
        ids = pred["ranked_unit_ids"]
        assert qid not in rows and len(ids) == len(set(ids)), key
        if complete:
            assert set(ids) == inventory.keys(), key
        else:
            assert len(ids) == 50, key
        chunks = [inventory[uid] for uid in ids]
        pages = list(dict.fromkeys(chunks))
        assert len(pages) >= 10, key
        if unit == "page":
            assert pages == chunks, key
        gold_rank = pages.index(gold) + 1 if gold in pages else None
        twin_rank = next((i for i, (doc, _) in enumerate(pages, 1) if doc == competitor), None)
        full_rank = gold_rank if complete else None
        above = twin_rank is not None and (gold_rank is None or twin_rank < gold_rank)
        if method == "m3":
            full_rank = pilot[qid]["first_relevant_page_rank"]
            assert full_rank == prior["first_relevant_page_rank"], key
            if gold_rank is not None:
                assert full_rank == gold_rank, key
            else:
                assert full_rank > len(pages) and twin_rank is not None, key
        row = {
            "comparison": pair,
            "reciprocal_rank": 1 / full_rank if full_rank else None,
            "reciprocal_rank_at_10": 1 / gold_rank if gold_rank and gold_rank <= 10 else 0,
            "recall_at_5": gold in pages[:5],
            "wrong_above_gold": above,
        }
        for level, ranking in (("chunk", chunks), ("page", pages)):
            present = any(doc == competitor for doc, _ in ranking[:5])
            row[f"wrong_at_5_{level}"] = present
            row[f"wrong_at_5_and_gold_miss_{level}"] = present and gold not in ranking[:5]
        for field in FIELDS:
            if field in prior:
                assert row[field] == prior[field], (key, field, row[field], prior[field])
        rows[qid] = row
    assert rows.keys() == saved.keys() == questions.keys() and len(saved_rows) == len(rows)
    assert Counter(r["comparison"] for r in rows.values()) == dict.fromkeys(PAIRS, 30)
    return list(rows.values())


def summarize(rows, pair):
    group = [r for r in rows if pair == "all" or r["comparison"] == pair]
    columns = [[r[field] for r in group] for field in FIELDS]
    return [None if None in values else mean(values) for values in columns]


def values(cells, delta=False):
    formatted = []
    for i, n in enumerate(cells):
        if n is None:
            formatted.append("—")
        elif delta:
            formatted.append(f"{n:+.4f}" if i < 2 else f"{100 * n:+.2f} pp")
        else:
            formatted.append(f"{n:.4f}" if i < 2 else f"{n:.2%}")
    return formatted


def line(cells):
    return "| " + " | ".join(cells) + " |"


def header(column):
    columns = ("Pair", column, *HEADERS)
    return [line(columns), line(["---"] * len(columns))]


def tables(data):
    lines = []
    for title, pairs in (("Per-pair results (30 questions each)", PAIRS),
                         ("Pooled results (90 questions)", {"all": "All pairs"})):
        lines.extend([f"## {title}", ""])
        for unit in ("page", "para512"):
            lines.extend([f"### {unit.title()}", "", *header("Method")])
            for pair, label in pairs.items():
                for (method, row_unit), rows in data.items():
                    if row_unit == unit:
                        lines.append(line([label, LABELS[method], *values(summarize(rows, pair))]))
            lines.append("")
    lines.extend([
        "## Changes between methods", "",
        "Deltas are later minus earlier. Positive Recall and MRR and negative Wrong rates indicate improvement. "
        "Rate changes are percentage points (pp). MRR changes are absolute. Cross-scope WAG deltas are omitted.", "",
    ])
    for unit in ("page", "para512"):
        transitions = [("m1", "m1-h"), ("m1-h", "m2")]
        if unit == "para512":
            transitions += [("m2", "m3"), ("m3", "m4"), ("m4-control", "m4")]
        lines.extend([f"### {unit.title()}", "", *header("Transition")])
        for pair, label in {**PAIRS, "all": "All pairs"}.items():
            for before, after in transitions:
                a, b = (summarize(data[method, unit], pair) for method in (before, after))
                delta = [None if x is None or y is None else y - x for x, y in zip(a, b)]
                if before.startswith("m4") != after.startswith("m4"):
                    delta[FIELDS.index("wrong_above_gold")] = None
                lines.append(line([label, f"{LABELS[before]} → {LABELS[after]}", *values(delta, True)]))
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    questions = matched_questions()
    inventory = {
        unit: {r["unit_id"]: (r["doc_id"], r["page_num"]) for r in read_jsonl(ROOT / "inputs" / file)}
        for unit, file in (("page", "pages.jsonl"), ("para512", "units.jsonl"))
    }
    pilot = {r["question_id"]: r for r in read_jsonl(ROOT / "per_question_metrics.jsonl")
             if r["method"] == "partial_m3_100-hybrid" and r["question_id"] in questions}
    data = {}
    for method, folder in (("m1", "m1_manual_confusion"), ("m1-h", "m1_h_manual_confusion")):
        for unit in inventory:
            data[method, unit] = audit(
                method, unit,
                Path(f"results/retrieval/{method}-{unit}-open-corpus/predictions.jsonl"),
                Path(f"results/{folder}/per_question.jsonl"), questions, inventory[unit], pilot,
            )
    for condition, method, unit, _ in sorted(CONDITIONS, key=lambda c: c[1]):
        folder = Path("results/twin_manual_matched90") / condition
        data[method, unit] = audit(method, unit, folder / "predictions.jsonl",
                                   folder / "per_question.jsonl", questions, inventory[unit], pilot)
    args.output.write_text(tables(data), encoding="utf-8")
    print(f"Verified {len(data)} conditions × {len(questions)} matched questions")


if __name__ == "__main__":
    main()
