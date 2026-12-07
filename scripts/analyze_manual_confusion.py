"""Measure how often a near-twin manual outranks the gold page, for any method.

Two pairs, chosen on orthogonal axes: Bosch oven against Electrolux oven is the
same appliance from a different brand, and Miele dishwasher against Miele heat
pump dryer is the same brand in a different category. Neither competitor has any
scored question of its own, so a competitor page in the ranking is always a false
positive and nothing has to be disentangled.

Point it at any saved retrieval run. Method, unit and regime are read from the
predictions rather than assumed from the directory name, because the runs are not
named uniformly -- compare results/retrieval/m2-para512-open-corpus against
results/retrieval/m4-partial_m3_100-hybrid.

Truncated rankings are handled explicitly. M4 reorders a depth-50 pool, so a gold
page M3 never retrieved is absent from the ranking altogether, as is a competitor
that no stage surfaced. An absent page is not in the top k, and a competitor that
appears while the gold page never does counts as outranking it. A full ranking
cannot produce either case, so the M1 and M1-H numbers are unaffected.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean

# Python puts this script's own directory on sys.path, not the repository
# root, so the project modules below are not importable without this. Mirrors
# scripts/run_calibration.py, which needs it for the same reason.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import corpus
from evaluation.metrics import unique_pages
from evaluation.retrieval import exclusion_reason

COMPARISONS = {
    "primary_same_category": ("bosch_oven", "electrolux_oven"),
    "secondary_cross_category": ("miele_dishwasher", "heat_pump_dryer"),
}
CUTOFFS = (1, 5, 10)


def targets() -> dict[str, tuple[str, str, dict]]:
    """The scored questions of each target manual, with the twin to watch for."""
    return {
        question["question_id"]: (label, competitor, question)
        for question in corpus.load_questions() if exclusion_reason(question) is None
        for label, (target, competitor) in COMPARISONS.items()
        if question["doc"] == target
    }


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        # predictions.jsonl is not committed, so a clone has the aggregates but
        # none of the rankings. Say which step produces it rather than raising a
        # bare FileNotFoundError from inside the analysis.
        raise SystemExit(f"Missing {path}. Run the retrieval stage first: "
                         f"bash scripts/m2_m4.sh retrieval")
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def page_ranks(prediction: dict) -> dict[tuple[str, int], int]:
    """One-based rank of each distinct page, in the order the ranking reaches it."""
    hits = prediction["ranked_chunks"]
    if [hit["unit_id"] for hit in hits] != prediction["ranked_unit_ids"]:
        raise ValueError(f"ranked_chunks disagrees with ranked_unit_ids: {prediction['question_id']}")
    units = [corpus.Unit(hit["unit_id"], hit["doc_id"], hit["page_num"], "", hit["extraction"])
             for hit in hits]
    return {page: rank for rank, page in enumerate(unique_pages(units), 1)}


def analyze(run_dir: Path) -> tuple[dict, list[dict]]:
    questions = targets()
    predictions = read_jsonl(run_dir / "predictions.jsonl")
    scored = {row["question_id"]: row for row in read_jsonl(run_dir / "per_question.jsonl")}

    identity = {(p["method"], p["unit"], p["regime"], p["ranking_complete"]) for p in predictions}
    if len(identity) != 1:
        raise ValueError(f"{run_dir}: mixed methods, units or regimes: {sorted(identity)}")
    method, unit, regime, complete = identity.pop()
    if regime != "open-corpus":
        raise ValueError(f"{run_dir}: confusion between manuals only arises in open-corpus")

    rows, seen = [], set()
    for prediction in predictions:
        question_id = prediction["question_id"]
        if question_id not in questions:
            continue
        if question_id in seen:
            raise ValueError(f"Duplicate prediction for {question_id}")
        seen.add(question_id)
        label, competitor, question = questions[question_id]

        ranks = page_ranks(prediction)
        gold_page = (question["doc"], question["gold_page"])
        gold = ranks.get(gold_page)
        twin = min((rank for page, rank in ranks.items() if page[0] == competitor), default=None)

        record = scored[question_id]
        if record["status"] != "evaluated":
            raise ValueError(f"{question_id} was not evaluated in {run_dir}")
        if record["gold_pages"] != [list(gold_page)]:
            raise ValueError(f"{question_id}: gold page disagrees with the saved evaluation")
        if record["first_relevant_page_rank"] != gold:
            raise ValueError(f"{question_id}: gold rank {gold} disagrees with the evaluator")

        flags = {}
        for k in CUTOFFS:
            flags[f"twin_top_{k}"] = twin is not None and twin <= k
        for k in (5, 10):
            in_top = gold is not None and gold <= k
            if record[f"recall_at_{k}"] != in_top:
                raise ValueError(f"{question_id}: recall@{k} disagrees with the evaluator")
            flags[f"gold_top_{k}"] = in_top
            flags[f"gold_miss_top_{k}"] = not in_top
            flags[f"twin_present_and_gold_miss_top_{k}"] = flags[f"twin_top_{k}"] and not in_top
        # A twin that appears while the gold page never does has outranked it.
        flags["twin_above_gold"] = twin is not None and (gold is None or twin < gold)
        flags["gold_absent"] = gold is None
        flags["twin_absent"] = twin is None

        rows.append({
            "method": method, "unit": unit, "comparison": label,
            "question_id": question_id, "question": question["question_text"],
            "target_manual": question["doc"], "competing_manual": competitor,
            "gold_page": question["gold_page"], "gold_page_rank": gold,
            "twin_page_rank": twin,
            "reciprocal_rank_at_10": record["reciprocal_rank_at_10"],
            **flags,
        })

    missing = questions.keys() - seen
    if missing:
        raise ValueError(f"{run_dir} has no prediction for {len(missing)} target questions")
    return {"method": method, "unit": unit, "regime": regime,
            "ranking_complete": complete, "run_dir": str(run_dir)}, rows


def summarize(identity: dict, rows: list[dict]) -> list[dict]:
    summaries = []
    for label, (target, competitor) in COMPARISONS.items():
        group = [row for row in rows if row["comparison"] == label]
        if not group:
            continue
        count = len(group)
        rates = {
            field: {"numerator": sum(row[field] for row in group),
                    "denominator": count,
                    "value": sum(row[field] for row in group) / count}
            for field, value in group[0].items() if isinstance(value, bool)
        }
        summaries.append({
            **identity, "comparison": label, "target_manual": target,
            "competing_manual": competitor, "questions": count, "rates": rates,
            # Truncated rankings have no full-ranking MRR, so MRR@10 is the only
            # figure comparable across every method.
            "mrr_at_10": {"value": mean(row["reciprocal_rank_at_10"] for row in group),
                          "denominator": count},
        })
    return summaries


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, action="append", required=True,
                        help="A saved retrieval run; repeat to compare several")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    summaries, rows = [], []
    for run_dir in args.run_dir:
        identity, run_rows = analyze(run_dir)
        summaries.extend(summarize(identity, run_rows))
        rows.extend(run_rows)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    with (args.output / "per_question.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=handle)

    print(f"{'method':<8}{'unit':<9}{'comparison':<26}{'twin@5':>8}{'gold@5':>8}"
          f"{'twin>gold':>11}{'twin&miss':>11}{'MRR@10':>9}")
    for row in summaries:
        rates = row["rates"]
        print(f"{row['method']:<8}{row['unit']:<9}{row['comparison']:<26}"
              f"{rates['twin_top_5']['numerator']:>5}/{row['questions']:<2}"
              f"{rates['gold_top_5']['numerator']:>5}/{row['questions']:<2}"
              f"{rates['twin_above_gold']['numerator']:>8}/{row['questions']:<2}"
              f"{rates['twin_present_and_gold_miss_top_5']['numerator']:>8}/{row['questions']:<2}"
              f"{row['mrr_at_10']['value']:>9.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
