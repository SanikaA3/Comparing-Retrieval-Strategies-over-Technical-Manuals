import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from corpus import Unit
from retrievers.frozen import FrozenRanking
from retrievers.rerank import RerankRetriever
from run_m4 import load_candidates, main

# An incomplete ranking needs at least ten distinct pages for the evaluator to
# compute every cutoff, so the fixture spans twelve. Page 2 of "target" holds the
# gold answer and is deliberately not first in the saved order.
UNITS = [
    Unit(f"target:p{page}:c0", "target", page,
         "match" if page == 2 else f"body {page}")
    for page in range(1, 11)
] + [
    Unit("other:p1:c0", "other", 1, "unrelated one"),
    Unit("other:p2:c0", "other", 2, "unrelated two"),
]
QUESTION = {
    "question_id": "q1", "question_text": "match", "doc": "target",
    "scoring": "full", "answerable": True, "gold_page": 2,
}
SAVED = [unit.unit_id for unit in UNITS[2:] + UNITS[:2]]


def write_candidates(path, *, method="partial_m3_100-hybrid", rows=None):
    records = rows if rows is not None else [{
        "question_id": "q1", "method": method, "regime": "open-corpus",
        "unit": "para512", "ranking_complete": False, "ranked_unit_ids": SAVED,
    }]
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    return path


class MatchScorer:
    """Ranks the literal text "match" first."""

    def score(self, query, texts):
        return [1.0 if text == "match" else 0.0 for text in texts]


class IdentityScorer:
    """Scores strictly by input position, so the order cannot change."""

    def score(self, query, texts):
        return [float(-i) for i in range(len(texts))]


class LoadCandidatesTests(unittest.TestCase):
    def test_returns_rankings_and_implied_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_candidates(Path(directory) / "c.jsonl")
            rankings, regime, unit, depth = load_candidates(path, "partial_m3_100-hybrid")
        self.assertEqual(rankings, {"q1": SAVED})
        self.assertEqual((regime, unit, depth), ("open-corpus", "para512", len(SAVED)))

    def test_reads_gzip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_candidates(Path(directory) / "c.jsonl.gz")
            rankings, *_ = load_candidates(path, "partial_m3_100-hybrid")
        self.assertEqual(list(rankings), ["q1"])

    def test_selects_only_the_requested_condition(self):
        rows = [
            {"question_id": "q1", "method": "original-hybrid", "regime": "open-corpus",
             "unit": "para512", "ranked_unit_ids": SAVED[:2]},
            {"question_id": "q1", "method": "partial_m3_100-hybrid", "regime": "open-corpus",
             "unit": "para512", "ranked_unit_ids": SAVED},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = write_candidates(Path(directory) / "c.jsonl", rows=rows)
            rankings, _, _, depth = load_candidates(path, "original-hybrid")
        self.assertEqual((rankings["q1"], depth), (SAVED[:2], 2))

    def test_rejects_unknown_condition(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_candidates(Path(directory) / "c.jsonl")
            with self.assertRaises(ValueError):
                load_candidates(path, "no-such-method")

    def test_rejects_records_that_disagree_on_settings(self):
        rows = [
            {"question_id": "q1", "method": "m", "regime": "open-corpus",
             "unit": "para512", "ranked_unit_ids": SAVED},
            {"question_id": "q2", "method": "m", "regime": "oracle-document",
             "unit": "para512", "ranked_unit_ids": SAVED},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = write_candidates(Path(directory) / "c.jsonl", rows=rows)
            with self.assertRaises(ValueError):
                load_candidates(path, "m")


class FrozenRankingTests(unittest.TestCase):
    def build(self):
        return FrozenRanking({"match": SAVED}, UNITS, regime="open-corpus")

    def test_replays_the_recorded_order(self):
        hits = self.build().retrieve("match", regime="open-corpus")
        self.assertEqual([u.unit_id for u in hits], SAVED)

    def test_top_k_truncates(self):
        hits = self.build().retrieve("match", regime="open-corpus", top_k=2)
        self.assertEqual([u.unit_id for u in hits], SAVED[:2])

    def test_rejects_a_different_regime(self):
        with self.assertRaises(ValueError):
            self.build().retrieve("match", regime="oracle-document")

    def test_rejects_an_unknown_question(self):
        with self.assertRaises(KeyError):
            self.build().retrieve("absent", regime="open-corpus")

    def test_rejects_unit_ids_outside_the_corpus(self):
        with self.assertRaises(ValueError):
            FrozenRanking({"match": ["ghost:p1:c0"]}, UNITS, regime="open-corpus")


class RerankOverFrozenTests(unittest.TestCase):
    def test_an_order_preserving_scorer_leaves_the_ranking_unchanged(self):
        first = FrozenRanking({"match": SAVED}, UNITS, regime="open-corpus")
        hits = RerankRetriever(first, IdentityScorer(), pool_size=len(SAVED)).retrieve(
            "match", regime="open-corpus")
        self.assertEqual([u.unit_id for u in hits], SAVED)

    def test_reranking_promotes_the_scored_match(self):
        first = FrozenRanking({"match": SAVED}, UNITS, regime="open-corpus")
        hits = RerankRetriever(first, MatchScorer(), pool_size=len(SAVED)).retrieve(
            "match", regime="open-corpus")
        self.assertEqual(hits[0].unit_id, "target:p2:c0")


class M4CliTests(unittest.TestCase):
    def run_cli(self, directory, scorer):
        candidates = write_candidates(Path(directory) / "c.jsonl.gz")
        output = Path(directory) / f"out-{scorer.__class__.__name__}"
        argv = ["run_m4.py", "--candidates", str(candidates),
                "--output-dir", str(output), "--reranker-revision", "0" * 40]
        with patch.object(sys, "argv", argv), patch(
            "run_m4.CrossEncoderScorer", return_value=scorer,
        ), patch("corpus.load_questions", return_value=[QUESTION]), patch(
            "corpus.load_units", return_value=UNITS,
        ):
            main()
        return output

    def test_cli_marks_the_run_incomplete_and_scores_it(self):
        with tempfile.TemporaryDirectory() as directory:
            output = self.run_cli(directory, MatchScorer())
            prediction = json.loads((output / "predictions.jsonl").read_text())
            self.assertEqual(prediction["method"], "m4")
            self.assertEqual(prediction["unit"], "para512")
            self.assertFalse(prediction["ranking_complete"])
            self.assertEqual(prediction["ranked_unit_ids"][0], "target:p2:c0")
            summary, = json.loads((output / "aggregate.json").read_text())
            self.assertEqual(summary["n_evaluated"], 1)
            self.assertEqual(summary["recall_at_5"], 1.0)

    def test_identity_scoring_reproduces_the_saved_ranking_exactly(self):
        with tempfile.TemporaryDirectory() as directory:
            output = self.run_cli(directory, IdentityScorer())
            prediction = json.loads((output / "predictions.jsonl").read_text())
            self.assertEqual(prediction["ranked_unit_ids"], SAVED)


if __name__ == "__main__":
    unittest.main()
