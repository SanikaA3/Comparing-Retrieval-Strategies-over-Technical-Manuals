import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from corpus import Unit
from run_hybrid import main


class HybridRetrievalTests(unittest.TestCase):
    def test_cli_fuses_full_rankings_and_scores_both_regimes(self):
        units = [
            Unit("target:p1", "target", 1, "dense"),
            Unit("target:p2", "target", 2, "match"),
            Unit("target:p3", "target", 3, "third"),
            Unit("other:p1", "other", 1, "unrelated"),
        ]
        question = {
            "question_id": "q1", "question_text": "match", "doc": "target",
            "scoring": "full", "answerable": True, "gold_page": 2,
        }
        encoder = Mock()
        encoder.settings = {"model": "offline-test"}
        encoder.encode.side_effect = lambda texts, query=False: (
            [[1, 0]] if query else [[1, 0], [0, 1], [0, -1], [-1, 0]]
        )
        with tempfile.TemporaryDirectory() as directory:
            for regime, expected_units in (
                ("open-corpus", units),
                ("oracle-document", units[:3]),
            ):
                output = Path(directory) / regime
                argv = [
                    "run_hybrid.py", "--regime", regime, "--revision", "0" * 40,
                    "--index", str(Path(directory) / "dense.npz"),
                    "--output-dir", str(output), "--rrf-k", "10",
                ]
                with self.subTest(regime=regime), patch.object(sys, "argv", argv), patch(
                    "run_dense.BGEEncoder", return_value=encoder,
                ), patch("corpus.load_questions", return_value=[question]), patch(
                    "corpus.load_units", return_value=units,
                ), patch("retrievers.bm25.tokenize", side_effect=str.split):
                    main()
                prediction = json.loads((output / "predictions.jsonl").read_text())
                self.assertEqual(prediction["method"], "m1-h")
                self.assertEqual(prediction["ranked_unit_ids"], [u.unit_id for u in expected_units])
                self.assertTrue(prediction["ranking_complete"])
                self.assertAlmostEqual(prediction["ranked_chunks"][0]["score"], 1 / 11 + 1 / 12)
                summary, = json.loads((output / "aggregate.json").read_text())
                self.assertEqual(summary["n_evaluated"], 1)
                self.assertEqual(summary["mrr"], 0.5)
