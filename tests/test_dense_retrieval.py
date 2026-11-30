import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import corpus
from corpus import Unit
from evaluation.retrieval import evaluate_run
from retrievers.dense import DenseRetriever
from run_dense import rank_question


class FakeEncoder:
    settings = {"model": "offline-test"}

    def __init__(self):
        self.calls = []

    def encode(self, texts, *, query=False):
        self.calls.append(query)
        return [[2, 0] if query or text == "match" else [0, 3] for text in texts]


class DenseRetrievalTests(unittest.TestCase):
    def test_cache_ranking_ties_and_oracle_filter(self):
        units = [
            Unit("other:p1", "other", 1, "match"),
            Unit("target:p2", "target", 2, "match"),
            Unit("target:p3", "target", 3, "different"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "m1.npz"
            encoder = FakeEncoder()
            first = DenseRetriever.load_or_build(path, units, encoder)
            self.assertEqual(encoder.calls, [False])
            encoder = FakeEncoder()
            resumed = DenseRetriever.load_or_build(path, units, encoder)
            self.assertEqual(encoder.calls, [])
            hits = resumed.retrieve_scored("query", regime="open-corpus", top_k=2)
            self.assertEqual(hits, [(units[0], 1.0), (units[1], 1.0)])
            self.assertEqual(first.retrieve("query", regime="open-corpus"), units)
            self.assertEqual(
                resumed.retrieve("query", regime="oracle-document", doc_id="target"),
                units[1:],
            )
            with self.assertRaisesRegex(ValueError, "corpus changed"):
                DenseRetriever.load_or_build(
                    path, [replace(units[0], text="changed"), *units[1:]], encoder,
                )

    def test_actual_corpus_units_flow_into_existing_evaluator(self):
        from evaluation.retrieval import exclusion_reason

        question = next(q for q in corpus.load_questions() if exclusion_reason(q) is None)
        source = next(u for u in corpus.load_units(docs=[question["doc"]])
                      if u.page_num == question["gold_page"])
        retriever = DenseRetriever([source], [[1, 0]], FakeEncoder())
        for regime in ("oracle-document", "open-corpus"):
            prediction = rank_question(retriever, question, regime=regime, unit="page")
            with patch("corpus.load_questions", return_value=[question]), patch(
                "corpus.load_units", return_value=[source],
            ):
                rows = evaluate_run([prediction], method="dense", regime=regime, unit="page")
            self.assertEqual(rows[0]["gold_pages"], [(source.doc_id, source.page_num)])
            self.assertEqual(prediction["ranked_unit_ids"], [source.unit_id])
            self.assertEqual(prediction["ranked_chunks"][0]["page_num"], source.page_num)
