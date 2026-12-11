"""Verify historical top-fives and recover full-rank metrics for the paper."""

import argparse
import json
from pathlib import Path
from statistics import mean

from evaluation.metrics import score_ranking
from m3_pilot.source.m3_common import write_jsonl
from run_m4 import load_candidates, load_replay_units
from scripts.analyze_m1_manual_confusion import COMPARISONS, RATE_COLUMNS
from scripts.run_twin_retrieval import ROOT, matched_questions, read_jsonl


RUNS = Path("results/twin_manual_matched90")
REFERENCE = {
    "oven": (
        "76.7 .574 70.0 30.0 13.3", "83.3 .717 50.0 20.0 10.0",
        "73.3 .622 56.7 26.7 13.3", "86.7 .716 50.0 16.7 3.3",
    ),
    "drill": (
        "70.0 .608 50.0 36.7 23.3", "66.7 .584 56.7 36.7 20.0",
        "80.0 .662 46.7 26.7 13.3", "66.7 .639 53.3 23.3 16.7",
    ),
    "car": (
        "90.0 .802 70.0 13.3 6.7", "80.0 .726 90.0 30.0 20.0",
        "90.0 .754 70.0 20.0 6.7", "80.0 .699 76.7 26.7 20.0",
    ),
}
BASELINES = (
    ("page", "M1"), ("page", "M1-H"), ("para512", "M1"), ("para512", "M1-H"),
)
ORDER = (
    ("page", "M1"), ("page", "M1-H"), ("page", "M2"),
    ("para512", "M1"), ("para512", "M1-H"), ("para512", "M2"),
    ("para512", "M3"), ("para512", "M4"),
)
FIELDS = ("recall_at_5", "reciprocal_rank", "wrong_at_5_page", "wrong_above_gold",
          "wrong_at_5_and_gold_miss_page")
CONTROL = "M4 original-hybrid control"


def index_rows(path, qids):
    rows = [r for r in read_jsonl(path) if r["question_id"] in qids]
    result = {r["question_id"]: r for r in rows}
    assert len(rows) == len(result) == len(qids) and result.keys() == qids, path
    return result


def verify_top_five(ids, units, gold, competitor, previous):
    chunks = [(units[uid].doc_id, units[uid].page_num) for uid in ids]
    pages = list(dict.fromkeys(chunks))
    assert previous["recall_at_5"] == (gold in pages[:5])
    for level, ranking in (("chunk", chunks), ("page", pages)):
        present = any(doc == competitor for doc, _ in ranking[:5])
        assert previous[f"wrong_at_5_{level}"] == present
        assert previous[f"wrong_at_5_and_gold_miss_{level}"] == (present and gold not in ranking[:5])


def recover_variant(variant, replay, questions, units, output):
    source = f"{variant}-hybrid"
    original, regime, unit, depth = load_candidates(ROOT / "top50_candidates.jsonl.gz", source)
    assert (regime, unit, depth) == ("open-corpus", "para512", 50)
    pilot = {r["question_id"]: r for r in read_jsonl(ROOT / "per_question_metrics.jsonl")
             if r["method"] == source and r["question_id"] in questions}
    assert pilot.keys() == questions.keys()
    contextual = variant == "partial_m3_100"
    folder = RUNS / ("m4-para512" if contextual else "m4-para512-control")
    reranked = index_rows(folder / "predictions.jsonl", questions.keys())
    saved_m4 = index_rows(folder / "per_question.jsonl", questions.keys())
    saved_m3 = index_rows(RUNS / "m3-para512/per_question.jsonl", questions.keys()) if contextual else {}
    replayed = index_rows(replay / f"{source}.jsonl", questions.keys())
    verified_tails, replayed_m3, completed_m4, m3_rows, m4_rows, checks = [], [], [], [], [], []
    for qid, q in questions.items():
        gold = (q["doc"], q["gold_page"])
        gold_rank = pilot[qid]["first_relevant_page_rank"]
        assert pilot[qid]["gold_pages"] == [list(gold)]
        assert pilot[qid]["reciprocal_rank"] == 1 / gold_rank
        pred = reranked[qid]
        head = original[qid]
        assert len(head) == len(set(head)) == depth
        assert set(pred["ranked_unit_ids"]) == set(head) and len(pred["ranked_unit_ids"]) == depth
        cpu_ids = replayed[qid]["ranked_unit_ids"]
        assert len(cpu_ids) == len(units) and set(cpu_ids) == units.keys()
        cpu_rank = score_ranking([units[i] for i in cpu_ids], {gold}, ranking_complete=True)
        head_matches = cpu_ids[:depth] == head
        gold_matches = cpu_rank["first_relevant_page_rank"] == gold_rank
        compatible = head_matches and gold_matches
        seen_pages = {(units[i].doc_id, units[i].page_num) for i in head}
        assert len(seen_pages) >= 10
        _, competitor = next((pair, twin) for pair, (target, twin) in COMPARISONS.items()
                             if target == q["doc"])
        verify_top_five(pred["ranked_unit_ids"], units, gold, competitor, saved_m4[qid])
        competing_in_head = any(doc == competitor for doc, _ in seen_pages)
        # Reordering a fixed set of chunks preserves the set and count of
        # distinct head pages. Any tail page therefore keeps its page rank.
        reranked_head_rank = saved_m4[qid]["first_relevant_page_rank"]
        assert (gold in seen_pages) == (reranked_head_rank is not None)
        assert (gold_rank <= len(seen_pages)) == (gold in seen_pages)
        final_rank = reranked_head_rank if reranked_head_rank is not None else gold_rank
        # An observed head hit resolves the ordering; if neither side appears
        # in the head, the historical tail is required to compare them.
        above = saved_m4[qid]["wrong_above_gold"] if (competing_in_head or gold in seen_pages) else None
        if compatible:
            merged = pred["ranked_unit_ids"] + cpu_ids[depth:]
            merged_metrics = score_ranking([units[i] for i in merged], {gold}, ranking_complete=True)
            assert merged_metrics["first_relevant_page_rank"] == final_rank
            verify_top_five(merged, units, gold, competitor, saved_m4[qid])
            completed_m4.append({
                "question_id": qid, "method": pred["method"], "unit": unit, "regime": regime,
                "ranking_complete": True, "ranked_unit_ids": merged,
                "source": "exact_head_and_gold_rank_cpu_tail",
            })
            verified_tails.append(qid)
        checks.append({
            "question_id": qid, "top50_order_exact": head_matches,
            "top50_set_exact": set(cpu_ids[:depth]) == set(head),
            "gold_rank_exact": gold_matches, "m4_tail_attached": compatible,
            "cpu_gold_page_rank": cpu_rank["first_relevant_page_rank"],
            "original_gold_page_rank": gold_rank,
        })
        m4_rows.append({
            **saved_m4[qid], "first_relevant_page_rank": final_rank,
            "reciprocal_rank": 1 / final_rank, "wrong_above_gold": above,
            "wrong_above_gold_scope": "full_order_resolved" if above is not None else "unknown",
            "full_rank_source": "reranked_head" if reranked_head_rank is not None else "invariant_tail_gold_rank",
            "ranking_complete": compatible,
        })
        if contextual:
            # Preserve the original M3 experiment rather than changing the
            # reported cohort to a different CPU realization of its ranking.
            old = saved_m3[qid]
            assert old["reciprocal_rank"] == pilot[qid]["reciprocal_rank"]
            assert old["recall_at_5"] == pilot[qid]["recall_at_5"]
            verify_top_five(head, units, gold, competitor, old)
            m3_rows.append({
                **old, "compatible_cpu_tail_available": compatible,
                "full_rank_source": "published_pilot",
            })
            replayed_m3.append({
                **replayed[qid], "top50_order_exact": head_matches,
                "gold_rank_exact": gold_matches,
            })
    tag = "m4" if contextual else "m4-control"
    if contextual:
        write_jsonl(output / "m3_cpu_predictions.jsonl", replayed_m3)
    write_jsonl(output / f"{tag}_compatible_complete_predictions.jsonl", completed_m4)
    write_jsonl(output / f"{tag}_recovery_checks.jsonl", checks)
    print(variant, f"compatible tails {len(verified_tails)}/90",
          f"exact heads {sum(r['top50_order_exact'] for r in checks)}/90",
          f"historical gold ranks reproduced {sum(r['gold_rank_exact'] for r in checks)}/90",
          f"unresolved W>G {sum(r['wrong_above_gold'] is None for r in m4_rows)}/90")
    return m3_rows, m4_rows


def stats(rows):
    values = [[r[key] for r in rows] for key in FIELDS]
    return [None if None in group else mean(group) for group in values]


def paper_values(rows):
    return [
        "--" if n is None else f"{n:.3f}".removeprefix("0") if i == 1 else f"{100*n:.1f}"
        for i, n in enumerate(stats(rows))
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    q = matched_questions()
    units = {u.unit_id: u for u in load_replay_units("para512", ROOT / "inputs/units.jsonl")}
    data = {}
    for method, folder in (("M1", "m1_manual_confusion"), ("M1-H", "m1_h_manual_confusion")):
        for unit in ("page", "para512"):
            data[unit, method] = [r for r in read_jsonl(Path("results", folder, "per_question.jsonl"))
                                  if r["unit"] == unit]
    for unit in ("page", "para512"):
        data[unit, "M2"] = list(index_rows(
            RUNS / f"m2-{unit}/per_question.jsonl", q.keys(),
        ).values())
    for pair in COMPARISONS:
        actual = tuple(" ".join(paper_values([r for r in data[key] if r["comparison"] == pair]))
                       for key in BASELINES)
        expected = REFERENCE[pair]
        if pair == "oven":
            group = [r for r in data["para512", "M1-H"] if r["comparison"] == pair]
            mrr = stats(group)[1]
            # The reference's .716 is reproducible by rounding .7154768 to
            # .7155 first. Print directly from the original scores here.
            assert f"{float(f'{mrr:.4f}'):.3f}" == "0.716"
            expected = (*expected[:3], expected[3].replace(".716", ".715"))
        assert actual == expected, (pair, actual, expected)
    args.output.mkdir(parents=True, exist_ok=False)
    data["para512", "M3"], data["para512", "M4"] = recover_variant(
        "partial_m3_100", args.replay, q, units, args.output,
    )
    _, data["para512", CONTROL] = recover_variant("original", args.replay, q, units, args.output)
    latex = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\hline",
             r"Setting & R@5 & MRR & W@5 & W$>$G & W+M \\", r"\hline"]
    report = [
        "# Full-rank twin-manual comparison", "",
        "N=30 per pair and N=90 pooled. R@5, W@5, W>G, and W+M are percentages. "
        "All MRR values use full distinct-page ranks. See the recovery notes for provenance.", "",
        "| Pair | Units | Method | R@5 | MRR | W@5 | W>G | W+M |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pair in (*COMPARISONS, "Pooled"):
        for unit, method in (*ORDER, ("para512", CONTROL)):
            group = [r for r in data[unit, method] if pair == "Pooled" or r["comparison"] == pair]
            assert len(group) == (90 if pair == "Pooled" else 30)
            values = paper_values(group)
            report.append("| " + " | ".join([pair.title(), unit, method, *values]) + " |")
            if pair != "Pooled" and method != CONTROL:
                setting = pair.title() + r" {\small " + ("P" if unit == "page" else "C") + f", {method}" + "}"
                latex.append(f"{setting:<23}& " + " & ".join(f"{v:>4}" for v in values) + r" \\")
        if pair != "Pooled":
            latex.append(r"\hline")
    latex.append(r"\end{tabular}")
    detailed = []
    for (unit, method), rows in data.items():
        assert len(rows) == 90 and {r["question_id"] for r in rows} == q.keys()
        for row in rows:
            if unit == "page":
                for metric in ("wrong_at_5", "wrong_at_5_and_gold_miss"):
                    assert row[f"{metric}_chunk"] == row[f"{metric}_page"]
            assert all(key in row for key in RATE_COLUMNS)
            detailed.append({**row, "report_method": method})
    write_jsonl(args.output / "per_question.jsonl", detailed)
    (args.output / "twin_manual.tex").write_text("\n".join(latex) + "\n", encoding="utf-8")
    (args.output / "comparison.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("Verified 11 exact reference rows and the documented oven MRR rounding difference")


if __name__ == "__main__":
    main()
