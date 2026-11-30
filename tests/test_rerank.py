import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from corpus import Unit
from retrievers.rerank import CrossEncoderScorer, RerankRetriever
from run_rerank import main

UNITS = [
    Unit("target:p1", "target", 1, "first"),
    Unit("target:p2", "target", 2, "match"),
    Unit("target:p3", "target", 3, "third"),
    Unit("other:p1", "other", 1, "unrelated"),
]
QUESTION = {
    "question_id": "q1", "question_text": "match", "doc": "target",
    "scoring": "full", "answerable": True, "gold_page": 2,
}


class FakeScorer:
    """Scores the literal text "match" above everything else."""

    def __init__(self):
        self.calls = []

    def score(self, query, texts):
        self.calls.append((query, list(texts)))
        return [1.0 if text == "match" else 0.0 for text in texts]


class StubStage:
    """A first stage that always returns UNITS, filtered by regime."""

    units = tuple(UNITS)

    def retrieve(self, query, *, regime, doc_id=None, top_k=None):
        hits = [u for u in UNITS if regime == "open-corpus" or u.doc_id == doc_id]
        return hits[:top_k]


class RerankRetrieverTests(unittest.TestCase):
    def test_reranks_pool_and_keeps_tail_in_first_stage_order(self):
        retriever = RerankRetriever(StubStage(), FakeScorer(), pool_size=2)
        hits = retriever.retrieve_scored("match", regime="open-corpus")
        self.assertEqual([u.unit_id for u, _ in hits],
                         ["target:p2", "target:p1", "target:p3", "other:p1"])
        self.assertEqual([score for _, score in hits], [1.0, 0.0, None, None])

    def test_only_the_pool_is_scored(self):
        scorer = FakeScorer()
        RerankRetriever(StubStage(), scorer, pool_size=2).retrieve("q", regime="open-corpus")
        self.assertEqual(scorer.calls, [("q", ["first", "match"])])

    def test_pool_larger_than_ranking_leaves_no_tail(self):
        hits = RerankRetriever(StubStage(), FakeScorer(), pool_size=99).retrieve_scored(
            "match", regime="open-corpus")
        self.assertEqual(len(hits), len(UNITS))
        self.assertNotIn(None, [score for _, score in hits])

    def test_ties_fall_back_to_first_stage_order(self):
        flat = Mock()
        flat.score.return_value = [0.0] * len(UNITS)
        hits = RerankRetriever(StubStage(), flat, pool_size=99).retrieve(
            "match", regime="open-corpus")
        self.assertEqual([u.unit_id for u in hits], [u.unit_id for u in UNITS])

    def test_oracle_regime_only_sees_the_gold_manual(self):
        hits = RerankRetriever(StubStage(), FakeScorer(), pool_size=99).retrieve(
            "match", regime="oracle-document", doc_id="target")
        self.assertEqual([u.doc_id for u in hits], ["target"] * 3)

    def test_top_k_limits_output_after_reranking(self):
        hits = RerankRetriever(StubStage(), FakeScorer(), pool_size=99).retrieve(
            "match", regime="open-corpus", top_k=1)
        self.assertEqual([u.unit_id for u in hits], ["target:p2"])

    def test_rejects_invalid_pool_size(self):
        for bad in (0, -1, True, 2.0):
            with self.subTest(pool_size=bad), self.assertRaises(ValueError):
                RerankRetriever(StubStage(), FakeScorer(), pool_size=bad)

    def test_rejects_invalid_top_k(self):
        retriever = RerankRetriever(StubStage(), FakeScorer(), pool_size=2)
        for bad in (0, -1, 1.5):
            with self.subTest(top_k=bad), self.assertRaises(ValueError):
                retriever.retrieve("match", regime="open-corpus", top_k=bad)

    def test_rejects_scorer_returning_wrong_count(self):
        broken = Mock()
        broken.score.return_value = [1.0]
        with self.assertRaises(ValueError):
            RerankRetriever(StubStage(), broken, pool_size=2).retrieve(
                "match", regime="open-corpus")


class CrossEncoderScorerTests(unittest.TestCase):
    def test_requires_a_pinned_revision(self):
        for bad in ("", "main", "abc", "0" * 39, "z" * 40):
            with self.subTest(revision=bad), self.assertRaises(ValueError):
                CrossEncoderScorer(revision=bad)

    def test_rejects_invalid_batch_size(self):
        with self.assertRaises(ValueError):
            CrossEncoderScorer(revision="0" * 40, batch_size=0)

    def test_empty_input_needs_no_model(self):
        scorer = CrossEncoderScorer(revision="0" * 40)
        self.assertEqual(scorer.score("q", []), [])
        self.assertIsNone(scorer.model)


class RerankCLITests(unittest.TestCase):
    def run_cli(self, directory, regime, pool_size):
        output = Path(directory) / f"{regime}-{pool_size}"
        encoder = Mock()
        encoder.settings = {"model": "offline-test"}
        encoder.encode.side_effect = lambda texts, query=False: (
            [[1, 0]] if query else [[1, 0], [0, 1], [0, -1], [-1, 0]]
        )
        argv = [
            "run_rerank.py", "--regime", regime, "--revision", "0" * 40,
            "--reranker-revision", "1" * 40, "--pool-size", str(pool_size),
            "--index", str(Path(directory) / "dense.npz"), "--output-dir", str(output),
        ]
        with patch.object(sys, "argv", argv), patch(
            "run_dense.BGEEncoder", return_value=encoder,
        ), patch("run_rerank.CrossEncoderScorer", return_value=FakeScorer()), patch(
            "corpus.load_questions", return_value=[QUESTION],
        ), patch("corpus.load_units", return_value=UNITS), patch(
            "retrievers.bm25.tokenize", side_effect=str.split,
        ):
            main()
        return output

    def test_cli_scores_both_regimes_through_the_shared_evaluator(self):
        with tempfile.TemporaryDirectory() as directory:
            for regime, expected in (("open-corpus", 4), ("oracle-document", 3)):
                output = self.run_cli(directory, regime, pool_size=99)
                prediction = json.loads((output / "predictions.jsonl").read_text())
                with self.subTest(regime=regime):
                    self.assertEqual(prediction["method"], "m2")
                    self.assertTrue(prediction["ranking_complete"])
                    self.assertEqual(len(prediction["ranked_unit_ids"]), expected)
                    self.assertEqual(prediction["ranked_unit_ids"][0], "target:p2")
                    self.assertEqual(prediction["ranked_chunks"][0]["score"], 1.0)
                    summary, = json.loads((output / "aggregate.json").read_text())
                    self.assertEqual(summary["n_evaluated"], 1)
                    self.assertEqual(summary["mrr"], 1.0)

    def test_cli_keeps_a_complete_ranking_when_only_a_pool_is_reranked(self):
        with tempfile.TemporaryDirectory() as directory:
            output = self.run_cli(directory, "open-corpus", pool_size=1)
            prediction = json.loads((output / "predictions.jsonl").read_text())
            self.assertTrue(prediction["ranking_complete"])
            self.assertEqual(len(prediction["ranked_unit_ids"]), 4)
            self.assertIsNone(prediction["ranked_chunks"][1]["score"])


if __name__ == "__main__":
    unittest.main()
