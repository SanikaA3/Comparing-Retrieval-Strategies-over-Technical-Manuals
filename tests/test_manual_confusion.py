"""Tests for the twin-manual confusion analysis.

The behaviour that matters is what happens to a truncated ranking, where the gold
page or the competing manual can be absent altogether. M4 reorders a depth-50
pool, so both cases are reachable there and neither is reachable for M1 or M1-H.
"""

import json
import tempfile
import unittest
from pathlib import Path

import corpus
from scripts.analyze_manual_confusion import COMPARISONS, analyze, summarize


def target_questions():
    from scripts.analyze_manual_confusion import targets
    return targets()


def build_run(folder: Path, *, method="m4", unit="para512", regime="open-corpus",
              complete=False, gold_rank=3, twin_rank=7, overrides=None):
    """A saved run placing each question's gold page and twin at chosen ranks.

    A rank of None leaves that page out of the ranking, which is what a truncated
    pool does. overrides maps a question id to its own (gold_rank, twin_rank).
    """
    folder.mkdir(parents=True, exist_ok=True)
    overrides = overrides or {}
    predictions, scored = [], []
    for question_id, (_, competitor, question) in sorted(target_questions().items()):
        gold, twin = overrides.get(question_id, (gold_rank, twin_rank))
        depth = max([r for r in (gold, twin, 10) if r is not None]) + 2
        pages = [("filler", 900 + i) for i in range(depth)]
        if gold is not None:
            pages[gold - 1] = (question["doc"], question["gold_page"])
        if twin is not None:
            pages[twin - 1] = (competitor, 1)
        chunks = [{"unit_id": f"{doc}:p{page}", "doc_id": doc, "page_num": page,
                   "extraction": "pymupdf4llm", "rank": rank, "score": 1.0 / rank}
                  for rank, (doc, page) in enumerate(pages, 1)]
        predictions.append({
            "question_id": question_id, "method": method, "unit": unit,
            "regime": regime, "ranking_complete": complete,
            "ranked_unit_ids": [chunk["unit_id"] for chunk in chunks],
            "ranked_chunks": chunks,
        })
        scored.append({
            "question_id": question_id, "status": "evaluated",
            "gold_pages": [[question["doc"], question["gold_page"]]],
            "first_relevant_page_rank": gold,
            "recall_at_5": gold is not None and gold <= 5,
            "recall_at_10": gold is not None and gold <= 10,
            "reciprocal_rank_at_10": 1 / gold if gold is not None and gold <= 10 else 0.0,
        })
    for name, rows in (("predictions.jsonl", predictions), ("per_question.jsonl", scored)):
        (folder / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return folder


class SetupTest(unittest.TestCase):
    def test_both_competitors_contribute_no_scored_questions(self):
        # This is what makes a competitor page an unambiguous false positive.
        scored = {q["doc"] for q in corpus.load_questions()
                  if q["scoring"] == "full" and q["answerable"]}
        for _, competitor in COMPARISONS.values():
            self.assertNotIn(competitor, scored, competitor)

    def test_each_target_contributes_thirty_questions(self):
        counts = {}
        for _, _, question in target_questions().values():
            counts[question["doc"]] = counts.get(question["doc"], 0) + 1
        self.assertEqual(counts, {target: 30 for target, _ in COMPARISONS.values()})


class FullRankingTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def row(self, **kwargs):
        folder = build_run(self.root / "run", method="m1-h", complete=True, **kwargs)
        _, rows = analyze(folder)
        return rows[0]

    def test_a_twin_below_the_gold_page_has_not_outranked_it(self):
        row = self.row(gold_rank=3, twin_rank=7)
        self.assertFalse(row["twin_above_gold"])
        self.assertTrue(row["gold_top_5"])
        self.assertFalse(row["twin_top_5"])

    def test_a_twin_above_the_gold_page_has_outranked_it(self):
        row = self.row(gold_rank=7, twin_rank=3)
        self.assertTrue(row["twin_above_gold"])
        self.assertTrue(row["twin_top_5"])
        self.assertFalse(row["gold_top_5"])
        self.assertTrue(row["twin_present_and_gold_miss_top_5"])

    def test_a_twin_in_the_ranking_but_below_the_cutoff_is_not_a_top_five_hit(self):
        row = self.row(gold_rank=1, twin_rank=9)
        self.assertFalse(row["twin_top_5"])
        self.assertTrue(row["twin_top_10"])
        self.assertFalse(row["twin_present_and_gold_miss_top_5"])


class TruncatedRankingTest(unittest.TestCase):
    """Only reachable for M4, whose ranking is a depth-50 pool."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def row(self, **kwargs):
        folder = build_run(self.root / "run", **kwargs)
        _, rows = analyze(folder)
        return rows[0]

    def test_an_absent_gold_page_is_outranked_by_any_twin_that_appears(self):
        row = self.row(gold_rank=None, twin_rank=4)
        self.assertTrue(row["gold_absent"])
        self.assertTrue(row["twin_above_gold"])
        self.assertTrue(row["twin_present_and_gold_miss_top_5"])
        self.assertFalse(row["gold_top_5"])
        self.assertEqual(row["reciprocal_rank_at_10"], 0.0)

    def test_an_absent_twin_never_counts_as_outranking(self):
        row = self.row(gold_rank=None, twin_rank=None)
        self.assertTrue(row["twin_absent"])
        self.assertFalse(row["twin_above_gold"])
        self.assertFalse(row["twin_top_10"])

    def test_an_absent_twin_with_a_present_gold_page_is_a_clean_hit(self):
        row = self.row(gold_rank=2, twin_rank=None)
        self.assertFalse(row["twin_above_gold"])
        self.assertTrue(row["gold_top_5"])


class ValidationTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def test_the_oracle_regime_is_refused(self):
        folder = build_run(self.root / "oracle", regime="oracle-document")
        with self.assertRaisesRegex(ValueError, "open-corpus"):
            analyze(folder)

    def test_a_directory_mixing_methods_is_refused(self):
        folder = build_run(self.root / "mixed")
        path = folder / "predictions.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        rows[0]["method"] = "m2"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "mixed methods"):
            analyze(folder)

    def test_a_missing_target_question_is_refused(self):
        folder = build_run(self.root / "short")
        path = folder / "predictions.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines()[:-1]
        path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "no prediction"):
            analyze(folder)

    def test_disagreement_with_the_saved_evaluation_is_refused(self):
        folder = build_run(self.root / "bad")
        path = folder / "per_question.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        rows[0]["recall_at_5"] = not rows[0]["recall_at_5"]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "recall@5"):
            analyze(folder)

    def test_inconsistent_chunk_and_unit_id_lists_are_refused(self):
        folder = build_run(self.root / "skew")
        path = folder / "predictions.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        rows[0]["ranked_unit_ids"] = rows[0]["ranked_unit_ids"][::-1]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "ranked_chunks disagrees"):
            analyze(folder)


class SummaryTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def test_rates_count_every_question_of_the_comparison(self):
        folder = build_run(self.root / "run", gold_rank=7, twin_rank=3)
        identity, rows = analyze(folder)
        summaries = summarize(identity, rows)
        self.assertEqual(len(summaries), len(COMPARISONS))
        for row in summaries:
            self.assertEqual(row["questions"], 30)
            self.assertEqual(row["rates"]["twin_above_gold"]["value"], 1.0)
            self.assertAlmostEqual(row["mrr_at_10"]["value"], 1 / 7)

    def test_the_identity_of_the_run_is_carried_into_every_summary(self):
        folder = build_run(self.root / "run", method="m2", complete=True)
        identity, rows = analyze(folder)
        for row in summarize(identity, rows):
            self.assertEqual((row["method"], row["unit"], row["ranking_complete"]),
                             ("m2", "para512", True))


if __name__ == "__main__":
    unittest.main()
