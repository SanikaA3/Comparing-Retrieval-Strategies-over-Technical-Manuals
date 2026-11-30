"""Tests for the non-judge answer-evaluation command line interface."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation.answer.cli import _atomic_write_json, main, run_evaluate
from evaluation.answer.evaluate_answers import load_answer_questions


EXACT_REVISION = "a" * 40


class FakeJudgeBackend:
    def __init__(self):
        self.calls = []

    def generate(self, messages):
        self.calls.append(messages)
        prompt = messages[-1]["content"]
        if "MALFORMED_JUDGE_OUTPUT" in prompt:
            return "not JSON"
        if "SCHEMA_INVALID_JUDGE_OUTPUT" in prompt:
            return '{"score": 5}'
        if "INFERENCE_FAILURE" in prompt:
            raise RuntimeError("synthetic inference failure")
        return json.dumps(
            {
                "score": 5,
                "label": "fully_correct",
                "error_types": [],
                "has_unsupported_claim": False,
                "rationale": "The answer matches the reference.",
            }
        )


class AnswerCliTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions = load_answer_questions()
        cls.answerable_questions = [
            question for question in cls.questions if question["answerable"]
        ]

    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        root = Path(self.temporary_directory.name)
        self.predictions_path = root / "predictions.jsonl"
        self.output_dir = root / "reports"

    def prediction_rows(self, *, overrides=None):
        overrides = overrides or {}
        rows = []
        for question in self.questions:
            row = {
                "question_id": question["question_id"],
                "method": "synthetic-cli-test",
                "retrieval_regime": "open-corpus",
                "generated_answer": (
                    question["gt_answer_snippet"]
                    if question["answerable"]
                    else "I cannot answer this question."
                ),
                "generation_status": "success",
            }
            row.update(overrides.get(question["question_id"], {}))
            rows.append(row)
        return rows

    def write_rows(self, rows):
        self.predictions_path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8",
        )

    def read_json(self, filename):
        return json.loads((self.output_dir / filename).read_text(encoding="utf-8"))

    def read_jsonl(self, filename):
        return [
            json.loads(line)
            for line in (self.output_dir / filename).read_text(encoding="utf-8").splitlines()
        ]


class CompleteEvaluationCliTests(AnswerCliTestCase):
    def test_complete_evaluation_writes_expected_reports_and_manifest(self):
        self.write_rows(self.prediction_rows())
        exit_code = main(
            [
                "evaluate",
                "--predictions",
                str(self.predictions_path),
                "--output-dir",
                str(self.output_dir),
            ]
        )
        self.assertEqual(exit_code, 0)
        self.assertEqual(
            {path.name for path in self.output_dir.iterdir()},
            {
                "per_question.jsonl",
                "evaluation_manifest.json",
                "lexical_report.json",
                "abstention_report.json",
            },
        )

        manifest = self.read_json("evaluation_manifest.json")
        self.assertEqual(manifest["expected_predictions"], 595)
        self.assertEqual(manifest["submitted_predictions"], 595)
        self.assertEqual(manifest["missing_predictions"], 0)
        self.assertEqual(manifest["successful_generations"], 595)
        self.assertEqual(manifest["failed_generations"], 0)
        self.assertFalse(manifest["allow_incomplete"])
        self.assertTrue(manifest["evaluation_complete"])
        self.assertTrue(manifest["official_report_ready"])
        self.assertEqual(manifest["method"], "synthetic-cli-test")
        self.assertEqual(manifest["retrieval_regime"], "open-corpus")
        self.assertEqual(
            manifest["prediction_schema_version"],
            "canonical-answer-prediction-v1",
        )

        per_question = self.read_jsonl("per_question.jsonl")
        self.assertEqual(len(per_question), 595)
        self.assertTrue(all("judge_evaluation" not in row for row in per_question))

    def test_reports_have_expected_population_and_lexical_denominators(self):
        self.write_rows(self.prediction_rows())
        run_evaluate(
            predictions_path=self.predictions_path,
            output_dir=self.output_dir,
        )
        lexical = self.read_json("lexical_report.json")
        abstention = self.read_json("abstention_report.json")

        self.assertEqual(lexical["overall"]["counts"]["total_eligible"], 595)
        self.assertEqual(lexical["overall"]["counts"]["answerable"], 510)
        self.assertEqual(lexical["overall"]["counts"]["scored_answers"], 510)
        self.assertEqual(
            lexical["by_strict"]["strict"]["counts"]["scored_answers"],
            313,
        )
        self.assertEqual(
            lexical["by_strict"]["non_strict"]["counts"]["scored_answers"],
            197,
        )
        self.assertEqual(
            set(lexical["by_scoring"]),
            {"full", "answers_only"},
        )

        primary = abstention["primary"]
        full_only = abstention["full_only_sensitivity"]
        self.assertEqual(primary["counts"]["total_questions"], 595)
        self.assertEqual(primary["counts"]["unanswerable_questions"], 85)
        self.assertEqual(full_only["counts"]["total_questions"], 560)
        self.assertEqual(full_only["counts"]["unanswerable_questions"], 80)

    def test_generation_failures_do_not_make_prediction_batch_incomplete(self):
        failed_id = self.answerable_questions[0]["question_id"]
        empty_id = self.answerable_questions[1]["question_id"]
        metadata = {
            "retrieved_units": [
                {
                    "doc_id": "twin-manual-distractor",
                    "page": 11,
                    "rank": 1,
                }
            ]
        }
        self.write_rows(
            self.prediction_rows(
                overrides={
                    failed_id: {
                        "generated_answer": "",
                        "generation_status": "failed",
                    },
                    empty_id: {
                        "generated_answer": "",
                        "generation_status": "success",
                        "metadata": metadata,
                    },
                }
            )
        )
        run_evaluate(
            predictions_path=self.predictions_path,
            output_dir=self.output_dir,
        )
        manifest = self.read_json("evaluation_manifest.json")
        self.assertTrue(manifest["evaluation_complete"])
        self.assertTrue(manifest["official_report_ready"])
        self.assertEqual(manifest["successful_generations"], 594)
        self.assertEqual(manifest["failed_generations"], 1)

        by_id = {
            row["question_id"]: row
            for row in self.read_jsonl("per_question.jsonl")
        }
        self.assertEqual(by_id[failed_id]["generation_status"], "failed")
        self.assertIsNone(by_id[failed_id]["lexical_scores"])
        self.assertEqual(by_id[empty_id]["generation_status"], "success")
        self.assertEqual(by_id[empty_id]["lexical_scores"]["token_f1"], 0.0)
        self.assertEqual(
            by_id[empty_id]["abstention_evaluation"]["outcome"],
            "empty_response",
        )
        self.assertEqual(by_id[empty_id]["metadata"], metadata)


class IncompleteAndFailureCliTests(AnswerCliTestCase):
    def test_incomplete_official_run_fails_before_creating_output_directory(self):
        rows = self.prediction_rows()[:-3]
        self.write_rows(rows)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            exit_code = main(
                [
                    "evaluate",
                    "--predictions",
                    str(self.predictions_path),
                    "--output-dir",
                    str(self.output_dir),
                ]
            )
        self.assertEqual(exit_code, 2)
        self.assertIn("missing predictions for 3 of 595", stderr.getvalue())
        self.assertIn(self.questions[-1]["question_id"], stderr.getvalue())
        self.assertFalse(self.output_dir.exists())

    def test_allow_incomplete_writes_all_questions_and_marks_development_run(self):
        submitted = self.questions[0]
        metadata = {"retrieved_doc_ids": ["wrong-twin", submitted["doc"]]}
        self.write_rows(
            [
                {
                    "question_id": submitted["question_id"],
                    "method": "partial-method",
                    "retrieval_regime": "open-corpus",
                    "generated_answer": "development answer",
                    "generation_status": "success",
                    "metadata": metadata,
                }
            ]
        )
        exit_code = main(
            [
                "evaluate",
                "--predictions",
                str(self.predictions_path),
                "--output-dir",
                str(self.output_dir),
                "--allow-incomplete",
            ]
        )
        self.assertEqual(exit_code, 0)
        manifest = self.read_json("evaluation_manifest.json")
        self.assertEqual(manifest["submitted_predictions"], 1)
        self.assertEqual(manifest["missing_predictions"], 594)
        self.assertTrue(manifest["allow_incomplete"])
        self.assertFalse(manifest["evaluation_complete"])
        self.assertFalse(manifest["official_report_ready"])

        rows = self.read_jsonl("per_question.jsonl")
        self.assertEqual(len(rows), 595)
        self.assertEqual(rows[0]["metadata"], metadata)
        self.assertEqual(
            sum(row["generation_status"] == "missing_prediction" for row in rows),
            594,
        )
        lexical = self.read_json("lexical_report.json")
        self.assertEqual(lexical["method"], "partial-method")
        self.assertEqual(lexical["retrieval_regime"], "open-corpus")

    def test_invalid_input_returns_nonzero_without_reports(self):
        self.predictions_path.write_text('{"broken":\n', encoding="utf-8")
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            exit_code = main(
                [
                    "evaluate",
                    "--predictions",
                    str(self.predictions_path),
                    "--output-dir",
                    str(self.output_dir),
                ]
            )
        self.assertEqual(exit_code, 2)
        self.assertIn("malformed JSON", stderr.getvalue())
        self.assertFalse(self.output_dir.exists())

    def test_unexpected_failure_returns_nonzero(self):
        self.write_rows(self.prediction_rows())
        stderr = io.StringIO()
        with patch(
            "evaluation.answer.cli.evaluate_predictions",
            side_effect=RuntimeError("synthetic unexpected failure"),
        ), contextlib.redirect_stderr(stderr):
            exit_code = main(
                [
                    "evaluate",
                    "--predictions",
                    str(self.predictions_path),
                    "--output-dir",
                    str(self.output_dir),
                ]
            )
        self.assertEqual(exit_code, 1)
        self.assertIn("synthetic unexpected failure", stderr.getvalue())
        self.assertFalse(self.output_dir.exists())


class AtomicOutputTests(AnswerCliTestCase):
    def test_atomic_writer_replaces_complete_file_and_leaves_no_temp_files(self):
        target = self.output_dir / "report.json"
        target.parent.mkdir()
        target.write_text('{"old": true}\n', encoding="utf-8")
        _atomic_write_json(target, {"new": True})
        self.assertEqual(json.loads(target.read_text()), {"new": True})
        self.assertEqual(list(target.parent.glob(".*.tmp")), [])

    def test_atomic_writer_failure_preserves_old_file_and_removes_temp_file(self):
        target = self.output_dir / "report.json"
        target.parent.mkdir()
        original = '{"old": true}\n'
        target.write_text(original, encoding="utf-8")
        with patch(
            "evaluation.answer.cli.os.replace",
            side_effect=OSError("synthetic replace failure"),
        ):
            with self.assertRaisesRegex(OSError, "synthetic replace failure"):
                _atomic_write_json(target, {"new": True})
        self.assertEqual(target.read_text(), original)
        self.assertEqual(list(target.parent.glob(".*.tmp")), [])


class JudgeEnabledCliTests(AnswerCliTestCase):
    def test_judge_run_writes_report_checkpoint_and_manifest_configuration(self):
        self.write_rows(self.prediction_rows())
        backend = FakeJudgeBackend()
        output = run_evaluate(
            predictions_path=self.predictions_path,
            output_dir=self.output_dir,
            judge=True,
            revision=EXACT_REVISION,
            max_new_tokens=128,
            pass_threshold=4,
            judge_backend=backend,
        )

        self.assertEqual(len(backend.calls), 510)
        self.assertTrue((self.output_dir / "judge_report.json").exists())
        self.assertTrue((self.output_dir / "judge_checkpoint.jsonl").exists())
        self.assertIn("judge_report", output)

        manifest = self.read_json("evaluation_manifest.json")
        configuration = manifest["judge_configuration"]
        self.assertTrue(manifest["evaluation_complete"])
        self.assertTrue(manifest["judge_evaluation_complete"])
        self.assertTrue(manifest["judge_report_ready"])
        self.assertTrue(manifest["official_report_ready"])
        self.assertEqual(manifest["judge_eligible_responses"], 510)
        self.assertEqual(manifest["judge_completed_responses"], 510)
        self.assertEqual(
            manifest["judge_completion_coverage"],
            {"value": 1.0, "numerator": 510, "denominator": 510},
        )
        self.assertEqual(
            manifest["judge_failure_counts"],
            {"inference_error": 0, "invalid_json": 0, "schema_error": 0},
        )
        self.assertEqual(configuration["model_id"], "Qwen/Qwen3-8B")
        self.assertEqual(configuration["revision"], EXACT_REVISION)
        self.assertEqual(configuration["tokenizer_revision"], EXACT_REVISION)
        self.assertEqual(configuration["max_new_tokens"], 128)
        self.assertEqual(configuration["pass_threshold"], 4)
        self.assertEqual(
            configuration["checkpoint_path"],
            str(self.output_dir / "judge_checkpoint.jsonl"),
        )

        report = self.read_json("judge_report.json")
        overall = report["experiments"][0]["overall"]
        self.assertEqual(overall["counts"]["eligible_judgments"], 510)
        self.assertEqual(overall["counts"]["completed_judgments"], 510)
        self.assertEqual(
            overall["counts"]["status_counts"]["skipped_unanswerable"],
            85,
        )

    def test_explicit_checkpoint_resumes_without_repeated_calls(self):
        self.write_rows(self.prediction_rows())
        checkpoint = Path(self.temporary_directory.name) / "custom-checkpoint.jsonl"
        first_backend = FakeJudgeBackend()
        run_evaluate(
            predictions_path=self.predictions_path,
            output_dir=self.output_dir,
            judge=True,
            revision=EXACT_REVISION,
            tokenizer_revision="b" * 40,
            checkpoint_path=checkpoint,
            judge_backend=first_backend,
        )
        self.assertEqual(len(first_backend.calls), 510)

        second_backend = FakeJudgeBackend()
        run_evaluate(
            predictions_path=self.predictions_path,
            output_dir=self.output_dir,
            judge=True,
            revision=EXACT_REVISION,
            tokenizer_revision="b" * 40,
            checkpoint_path=checkpoint,
            judge_backend=second_backend,
        )
        self.assertEqual(second_backend.calls, [])
        manifest = self.read_json("evaluation_manifest.json")
        self.assertEqual(
            manifest["judge_configuration"]["checkpoint_path"],
            str(checkpoint),
        )

    def test_skips_failed_empty_and_unanswerable_responses(self):
        failed_id = self.answerable_questions[0]["question_id"]
        empty_id = self.answerable_questions[1]["question_id"]
        refusal_id = self.answerable_questions[2]["question_id"]
        self.write_rows(
            self.prediction_rows(
                overrides={
                    failed_id: {
                        "generated_answer": "",
                        "generation_status": "failed",
                    },
                    empty_id: {"generated_answer": ""},
                    refusal_id: {
                        "generated_answer": "I cannot answer this question."
                    },
                }
            )
        )
        backend = FakeJudgeBackend()
        run_evaluate(
            predictions_path=self.predictions_path,
            output_dir=self.output_dir,
            judge=True,
            revision=EXACT_REVISION,
            judge_backend=backend,
        )
        self.assertEqual(len(backend.calls), 508)
        report = self.read_json("judge_report.json")
        statuses = report["experiments"][0]["overall"]["counts"]["status_counts"]
        self.assertEqual(statuses["skipped_generation_failure"], 1)
        self.assertEqual(statuses["skipped_empty_response"], 1)
        self.assertEqual(statuses["skipped_unanswerable"], 85)

        by_id = {
            row["question_id"]: row
            for row in self.read_jsonl("per_question.jsonl")
        }
        self.assertEqual(
            by_id[refusal_id]["judge_evaluation"]["status"],
            "complete",
        )

    def test_judge_failures_remain_diagnostic_and_make_judge_incomplete(self):
        malformed_id = self.answerable_questions[0]["question_id"]
        schema_id = self.answerable_questions[1]["question_id"]
        inference_id = self.answerable_questions[2]["question_id"]
        self.write_rows(
            self.prediction_rows(
                overrides={
                    malformed_id: {"generated_answer": "MALFORMED_JUDGE_OUTPUT"},
                    schema_id: {"generated_answer": "SCHEMA_INVALID_JUDGE_OUTPUT"},
                    inference_id: {"generated_answer": "INFERENCE_FAILURE"},
                }
            )
        )
        run_evaluate(
            predictions_path=self.predictions_path,
            output_dir=self.output_dir,
            judge=True,
            revision=EXACT_REVISION,
            judge_backend=FakeJudgeBackend(),
        )
        manifest = self.read_json("evaluation_manifest.json")
        self.assertTrue(manifest["evaluation_complete"])
        self.assertFalse(manifest["judge_evaluation_complete"])
        self.assertFalse(manifest["judge_report_ready"])
        self.assertFalse(manifest["official_report_ready"])
        self.assertEqual(manifest["judge_completed_responses"], 507)
        self.assertEqual(
            manifest["judge_failure_counts"],
            {"inference_error": 1, "invalid_json": 1, "schema_error": 1},
        )

        by_id = {
            row["question_id"]: row
            for row in self.read_jsonl("per_question.jsonl")
        }
        self.assertEqual(
            by_id[malformed_id]["judge_evaluation"]["status"],
            "invalid_json",
        )
        self.assertIn(
            "raw_response",
            by_id[malformed_id]["judge_evaluation"],
        )
        self.assertEqual(
            by_id[schema_id]["judge_evaluation"]["status"],
            "schema_error",
        )
        self.assertEqual(
            by_id[inference_id]["judge_evaluation"]["status"],
            "inference_error",
        )

    def test_allow_incomplete_tracks_prediction_and_judge_completion_separately(self):
        submitted = self.answerable_questions[0]
        self.write_rows(
            [
                {
                    "question_id": submitted["question_id"],
                    "method": "partial-judge-test",
                    "retrieval_regime": "oracle-manual",
                    "generated_answer": submitted["gt_answer_snippet"],
                    "generation_status": "success",
                }
            ]
        )
        run_evaluate(
            predictions_path=self.predictions_path,
            output_dir=self.output_dir,
            allow_incomplete=True,
            judge=True,
            revision=EXACT_REVISION,
            judge_backend=FakeJudgeBackend(),
        )
        manifest = self.read_json("evaluation_manifest.json")
        self.assertFalse(manifest["evaluation_complete"])
        self.assertTrue(manifest["judge_evaluation_complete"])
        self.assertEqual(manifest["judge_eligible_responses"], 1)
        self.assertEqual(manifest["judge_completed_responses"], 1)
        self.assertFalse(manifest["official_report_ready"])
        report = self.read_json("judge_report.json")
        statuses = report["experiments"][0]["overall"]["counts"]["status_counts"]
        self.assertEqual(statuses["skipped_missing_prediction"], 509)

    def test_judge_cli_requires_exact_revision_before_writing_reports(self):
        self.write_rows(self.prediction_rows())
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            exit_code = main(
                [
                    "evaluate",
                    "--predictions",
                    str(self.predictions_path),
                    "--output-dir",
                    str(self.output_dir),
                    "--judge",
                    "--revision",
                    "main",
                ]
            )
        self.assertEqual(exit_code, 2)
        self.assertIn("40-character checkpoint commit hash", stderr.getvalue())
        self.assertFalse(self.output_dir.exists())

    def test_unavailable_real_backend_returns_nonzero_without_reports(self):
        self.write_rows(self.prediction_rows())

        class UnavailableBackend:
            def __init__(self, **kwargs):
                pass

            def load(self):
                raise RuntimeError("optional judge runtime unavailable")

        stderr = io.StringIO()
        with patch(
            "evaluation.answer.judge_backends.TransformersJudgeBackend",
            UnavailableBackend,
        ), contextlib.redirect_stderr(stderr):
            exit_code = main(
                [
                    "evaluate",
                    "--predictions",
                    str(self.predictions_path),
                    "--output-dir",
                    str(self.output_dir),
                    "--judge",
                    "--revision",
                    EXACT_REVISION,
                ]
            )
        self.assertEqual(exit_code, 1)
        self.assertIn("optional judge runtime unavailable", stderr.getvalue())
        self.assertFalse(self.output_dir.exists())

    def test_checkpoint_cannot_replace_a_report_artifact(self):
        self.write_rows(self.prediction_rows())
        with self.assertRaisesRegex(
            ValueError,
            "must not overwrite an evaluation report",
        ):
            run_evaluate(
                predictions_path=self.predictions_path,
                output_dir=self.output_dir,
                judge=True,
                revision=EXACT_REVISION,
                checkpoint_path=self.output_dir / "judge_report.json",
                judge_backend=FakeJudgeBackend(),
            )
        self.assertFalse(self.output_dir.exists())

if __name__ == "__main__":
    unittest.main()
