"""Tests for canonical answer-prediction JSONL loading."""

import json
import tempfile
import unittest
from pathlib import Path

from evaluation.answer.evaluate_answers import (
    evaluate_predictions,
    load_answer_questions,
)
from evaluation.answer.prediction_io import (
    PredictionFileError,
    load_canonical_predictions,
)


def make_question(question_id="manual_Q001", **overrides):
    question = {
        "question_id": question_id,
        "question_text": "What voltage does the unit require?",
        "gt_answer_snippet": "120 volts",
        "doc": "manual",
        "category": "Specification Lookup",
        "answerable": True,
        "strict": True,
        "scoring": "full",
    }
    question.update(overrides)
    return question


def canonical_row(question_id="manual_Q001", **overrides):
    row = {
        "question_id": question_id,
        "method": "future-method",
        "retrieval_regime": "future-regime",
        "generated_answer": "120 volts",
        "generation_status": "success",
    }
    row.update(overrides)
    return row


class PredictionFileTestCase(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.path = Path(self.temporary_directory.name) / "predictions.jsonl"
        self.questions = [
            make_question("manual_Q001"),
            make_question("manual_Q002"),
            make_question("manual_Q003"),
        ]

    def write_rows(self, rows):
        self.path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8",
        )


class CanonicalPredictionLoadingTests(PredictionFileTestCase):
    def test_loads_successful_answer_and_converts_status(self):
        self.write_rows([canonical_row()])
        predictions = load_canonical_predictions(
            self.path,
            questions=self.questions,
        )
        self.assertEqual(
            predictions,
            [
                {
                    "question_id": "manual_Q001",
                    "method": "future-method",
                    "retrieval_regime": "future-regime",
                    "generated_answer": "120 volts",
                    "generation_success": True,
                }
            ],
        )

    def test_preserves_successful_empty_answer(self):
        self.write_rows([canonical_row(generated_answer="")])
        prediction = load_canonical_predictions(
            self.path,
            questions=self.questions,
        )[0]
        self.assertEqual(prediction["generated_answer"], "")
        self.assertTrue(prediction["generation_success"])

    def test_failed_generation_is_distinct_from_successful_empty_answer(self):
        self.write_rows(
            [
                canonical_row("manual_Q001", generated_answer=""),
                canonical_row(
                    "manual_Q002",
                    generated_answer="",
                    generation_status="failed",
                ),
            ]
        )
        predictions = load_canonical_predictions(
            self.path,
            questions=self.questions,
        )
        self.assertTrue(predictions[0]["generation_success"])
        self.assertFalse(predictions[1]["generation_success"])

    def test_preserves_nested_retrieval_metadata_without_modification(self):
        metadata = {
            "retrieved_units": [
                {
                    "unit_id": "other-manual:p7:u2",
                    "doc_id": "other-manual",
                    "page": 7,
                    "rank": 1,
                    "score": 0.875,
                }
            ],
            "candidate_doc_ids": ["other-manual", "manual"],
            "reranker": {"enabled": True, "scores": [0.9, 0.2]},
        }
        self.write_rows([canonical_row(metadata=metadata)])
        prediction = load_canonical_predictions(
            self.path,
            questions=self.questions,
        )[0]
        self.assertEqual(prediction["metadata"], metadata)

    def test_partial_file_loads_and_missing_predictions_remain_absent(self):
        self.write_rows([canonical_row("manual_Q002")])
        predictions = load_canonical_predictions(
            self.path,
            questions=self.questions,
        )
        self.assertEqual([row["question_id"] for row in predictions], ["manual_Q002"])
        results = evaluate_predictions(predictions, questions=self.questions)
        self.assertEqual(
            [result["generation_status"] for result in results],
            ["missing_prediction", "success", "missing_prediction"],
        )

    def test_method_and_regime_names_are_not_hardcoded(self):
        self.write_rows(
            [
                canonical_row(
                    method="new-research-method-v7",
                    retrieval_regime="future-shared-corpus",
                )
            ]
        )
        prediction = load_canonical_predictions(
            self.path,
            questions=self.questions,
        )[0]
        self.assertEqual(prediction["method"], "new-research-method-v7")
        self.assertEqual(prediction["retrieval_regime"], "future-shared-corpus")


class CanonicalPredictionValidationTests(PredictionFileTestCase):
    def assert_file_error(self, message):
        with self.assertRaisesRegex(PredictionFileError, message) as context:
            load_canonical_predictions(self.path, questions=self.questions)
        self.assertIn(str(self.path), str(context.exception))

    def test_rejects_malformed_json_with_line_number(self):
        self.path.write_text(
            json.dumps(canonical_row()) + "\n" + '{"broken":\n',
            encoding="utf-8",
        )
        self.assert_file_error(r":2: malformed JSON")

    def test_rejects_blank_jsonl_row(self):
        self.path.write_text(
            json.dumps(canonical_row()) + "\n\n",
            encoding="utf-8",
        )
        self.assert_file_error(r":2: blank JSONL row")

    def test_rejects_non_object_row(self):
        self.path.write_text("[]\n", encoding="utf-8")
        self.assert_file_error(r":1: prediction row must be a JSON object")

    def test_rejects_each_missing_required_field(self):
        for field in (
            "question_id",
            "method",
            "retrieval_regime",
            "generated_answer",
            "generation_status",
        ):
            with self.subTest(field=field):
                row = canonical_row()
                del row[field]
                self.write_rows([row])
                self.assert_file_error(rf":1: missing required fields: {field}")

    def test_rejects_unknown_top_level_fields(self):
        self.write_rows([canonical_row(generation_success=True, answer="alias")])
        self.assert_file_error(
            r":1: unknown top-level fields: answer, generation_success"
        )

    def test_rejects_invalid_required_field_types(self):
        invalid = {
            "question_id": None,
            "method": 1,
            "retrieval_regime": [],
            "generated_answer": None,
            "generation_status": True,
        }
        for field, value in invalid.items():
            with self.subTest(field=field):
                self.write_rows([canonical_row(**{field: value})])
                self.assert_file_error(r":1:")

    def test_rejects_empty_required_identifiers(self):
        for field in ("question_id", "method", "retrieval_regime"):
            with self.subTest(field=field):
                self.write_rows([canonical_row(**{field: ""})])
                self.assert_file_error(rf":1: {field} must be a non-empty string")

    def test_rejects_unknown_generation_status(self):
        self.write_rows([canonical_row(generation_status="timeout")])
        self.assert_file_error(r":1: generation_status must be one of: failed, success")

    def test_rejects_non_object_metadata(self):
        for metadata in ([], "metadata", None):
            with self.subTest(metadata=metadata):
                self.write_rows([canonical_row(metadata=metadata)])
                self.assert_file_error(r":1: metadata must be a JSON object")

    def test_rejects_unknown_benchmark_question_id(self):
        self.write_rows([canonical_row("unknown_Q999")])
        self.assert_file_error(r":1: unknown benchmark question_id: unknown_Q999")

    def test_rejects_duplicate_question_id_on_later_line(self):
        self.write_rows([canonical_row(), canonical_row()])
        self.assert_file_error(r":2: duplicate question_id: manual_Q001")

    def test_rejects_mixed_methods(self):
        self.write_rows(
            [
                canonical_row("manual_Q001", method="B1"),
                canonical_row("manual_Q002", method="M1"),
            ]
        )
        self.assert_file_error(r":2: mixed experiment identity")

    def test_rejects_mixed_retrieval_regimes(self):
        self.write_rows(
            [
                canonical_row("manual_Q001", retrieval_regime="open-corpus"),
                canonical_row("manual_Q002", retrieval_regime="oracle-document"),
            ]
        )
        self.assert_file_error(r":2: mixed experiment identity")

    def test_rejects_empty_file(self):
        self.path.write_text("", encoding="utf-8")
        self.assert_file_error("prediction file is empty")


class ExistingEvaluatorCompatibilityTests(PredictionFileTestCase):
    def test_actual_eligible_ids_flow_directly_into_existing_evaluator(self):
        questions = load_answer_questions()
        successful_question = next(q for q in questions if q["answerable"])
        failed_question = next(
            q
            for q in questions
            if q["answerable"]
            and q["question_id"] != successful_question["question_id"]
        )
        metadata = {
            "retrieved_units": [
                {
                    "doc_id": "twin-manual-distractor",
                    "page": 42,
                    "rank": 1,
                }
            ]
        }
        self.write_rows(
            [
                canonical_row(
                    successful_question["question_id"],
                    generated_answer=successful_question["gt_answer_snippet"],
                    metadata=metadata,
                ),
                canonical_row(
                    failed_question["question_id"],
                    generated_answer="",
                    generation_status="failed",
                ),
            ]
        )

        predictions = load_canonical_predictions(self.path, questions=questions)
        results = evaluate_predictions(predictions, questions=questions)
        by_id = {result["question_id"]: result for result in results}

        successful = by_id[successful_question["question_id"]]
        self.assertEqual(successful["generation_status"], "success")
        self.assertEqual(successful["lexical_scores"]["exact_match"], 1.0)
        self.assertEqual(successful["metadata"], metadata)

        failed = by_id[failed_question["question_id"]]
        self.assertEqual(failed["generation_status"], "failed")
        self.assertIsNone(failed["lexical_scores"])

        self.assertEqual(len(results), 595)
        self.assertEqual(
            sum(result["generation_status"] == "missing_prediction" for result in results),
            593,
        )

    def test_default_question_loading_uses_answer_eligible_population(self):
        question = load_answer_questions()[0]
        self.write_rows([canonical_row(question["question_id"])])
        predictions = load_canonical_predictions(self.path)
        self.assertEqual(predictions[0]["question_id"], question["question_id"])
