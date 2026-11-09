"""Tests for the synthetic Qwen3 calibration smoke-test workflow."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation.answer.cli import (
    _load_calibration_cases,
    main,
    run_smoke_judge,
)
from evaluation.answer.llm_judge import SCORE_LABELS


EXACT_REVISION = "c" * 40
FIXTURE = (
    Path(__file__).parents[1]
    / "evaluation"
    / "answer"
    / "judge_calibration_cases.jsonl"
)


def judge_response(score):
    return json.dumps(
        {
            "score": score,
            "label": SCORE_LABELS[score],
            "error_types": [],
            "has_unsupported_claim": False,
            "rationale": f"Synthetic judge response with score {score}.",
        }
    )


class SequenceBackend:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate(self, messages):
        self.calls.append(messages)
        response = self.responses[len(self.calls) - 1]
        if isinstance(response, Exception):
            raise response
        return response


class SmokeJudgeCliTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.output_dir = self.root / "outputs"

    def read_json(self, filename):
        return json.loads((self.output_dir / filename).read_text())

    def read_jsonl(self, filename):
        return [
            json.loads(line)
            for line in (self.output_dir / filename).read_text().splitlines()
        ]

    def test_actual_fixture_loads_all_twenty_balanced_synthetic_cases(self):
        cases = _load_calibration_cases(FIXTURE)
        self.assertEqual(len(cases), 20)
        self.assertEqual(len({case["case_id"] for case in cases}), 20)
        self.assertTrue(all(case["synthetic"] is True for case in cases))
        self.assertEqual(
            {
                score: sum(
                    case["proposed_human_score"] == score for case in cases
                )
                for score in SCORE_LABELS
            },
            {1: 4, 2: 4, 3: 4, 4: 4, 5: 4},
        )

    def test_exact_agreement_writes_reproducible_synthetic_outputs(self):
        cases = _load_calibration_cases(FIXTURE)
        backend = SequenceBackend(
            [judge_response(case["proposed_human_score"]) for case in cases]
        )
        result = run_smoke_judge(
            calibration_path=FIXTURE,
            output_dir=self.output_dir,
            revision=EXACT_REVISION,
            judge_backend=backend,
        )

        self.assertEqual(len(backend.calls), 20)
        self.assertEqual(
            {path.name for path in self.output_dir.iterdir()},
            {
                "calibration_per_case.jsonl",
                "calibration_report.json",
                "calibration_manifest.json",
            },
        )
        report = result["report"]
        self.assertEqual(
            report["agreement"]["exact_score"],
            {"value": 1.0, "numerator": 20, "denominator": 20},
        )
        self.assertEqual(
            report["agreement"]["within_one_point"],
            {"value": 1.0, "numerator": 20, "denominator": 20},
        )
        self.assertEqual(
            report["agreement"]["mean_absolute_score_difference"],
            {"value": 0.0, "denominator": 20},
        )
        self.assertEqual(report["disagreements_for_human_review"], [])

        manifest = self.read_json("calibration_manifest.json")
        self.assertEqual(manifest["result_type"], "synthetic_judge_calibration")
        self.assertTrue(manifest["synthetic"])
        self.assertTrue(manifest["provisional_labels"])
        self.assertEqual(manifest["revision"], EXACT_REVISION)
        self.assertEqual(manifest["tokenizer_revision"], EXACT_REVISION)
        self.assertIn("not independently validated", manifest["disclaimer"])
        per_case = self.read_jsonl("calibration_per_case.jsonl")
        self.assertEqual(len(per_case), 20)
        self.assertTrue(
            all(row["judge_evaluation"]["raw_response"] for row in per_case)
        )
        self.assertTrue(
            all(row["judge_evaluation"]["prompt_version"] for row in per_case)
        )

    def test_agreement_statistics_and_disagreement_review_summary(self):
        cases = _load_calibration_cases(FIXTURE)
        scores = [case["proposed_human_score"] for case in cases]
        scores[0] = 4
        scores[1] = 3
        backend = SequenceBackend([judge_response(score) for score in scores])
        run_smoke_judge(
            calibration_path=FIXTURE,
            output_dir=self.output_dir,
            revision=EXACT_REVISION,
            judge_backend=backend,
        )
        report = self.read_json("calibration_report.json")
        self.assertEqual(
            report["agreement"]["exact_score"],
            {"value": 0.9, "numerator": 18, "denominator": 20},
        )
        self.assertEqual(
            report["agreement"]["within_one_point"],
            {"value": 0.95, "numerator": 19, "denominator": 20},
        )
        self.assertEqual(
            report["agreement"]["mean_absolute_score_difference"],
            {"value": 0.15, "denominator": 20},
        )
        disagreements = report["disagreements_for_human_review"]
        self.assertEqual(len(disagreements), 2)
        self.assertEqual(
            {item["case_id"] for item in disagreements},
            {cases[0]["case_id"], cases[1]["case_id"]},
        )
        self.assertTrue(all(item["review_note"] for item in disagreements))
        self.assertTrue(all(item["judge_rationale"] for item in disagreements))

    def test_failed_outputs_are_excluded_from_statistics_and_reduce_coverage(self):
        cases = _load_calibration_cases(FIXTURE)
        responses = [
            judge_response(case["proposed_human_score"]) for case in cases
        ]
        responses[0] = "not JSON"
        responses[1] = RuntimeError("synthetic inference failure")
        backend = SequenceBackend(responses)
        run_smoke_judge(
            calibration_path=FIXTURE,
            output_dir=self.output_dir,
            revision=EXACT_REVISION,
            judge_backend=backend,
        )
        report = self.read_json("calibration_report.json")
        self.assertEqual(report["counts"]["completed"], 18)
        self.assertEqual(report["counts"]["failed"], 2)
        self.assertEqual(report["counts"]["status_counts"]["invalid_json"], 1)
        self.assertEqual(
            report["counts"]["status_counts"]["inference_error"],
            1,
        )
        self.assertEqual(
            report["coverage"],
            {"value": 0.9, "numerator": 18, "denominator": 20},
        )
        self.assertEqual(
            report["agreement"]["exact_score"],
            {"value": 1.0, "numerator": 18, "denominator": 18},
        )
        per_case = self.read_jsonl("calibration_per_case.jsonl")
        self.assertEqual(per_case[0]["judge_evaluation"]["status"], "invalid_json")
        self.assertEqual(per_case[0]["judge_evaluation"]["raw_response"], "not JSON")
        self.assertIsNone(
            per_case[0]["calibration_comparison"]["absolute_score_difference"]
        )
        self.assertEqual(
            per_case[1]["judge_evaluation"]["status"],
            "inference_error",
        )

    def test_malformed_and_missing_calibration_files_fail_clearly(self):
        malformed = self.root / "malformed.jsonl"
        malformed.write_text('{"case_id":\n', encoding="utf-8")
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            malformed_exit = main(
                [
                    "smoke-judge",
                    "--calibration",
                    str(malformed),
                    "--output-dir",
                    str(self.output_dir),
                    "--revision",
                    EXACT_REVISION,
                ]
            )
        self.assertEqual(malformed_exit, 2)
        self.assertIn("malformed JSON", stderr.getvalue())
        self.assertIn("line 1", stderr.getvalue())

        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            missing_exit = main(
                [
                    "smoke-judge",
                    "--calibration",
                    str(self.root / "missing.jsonl"),
                    "--output-dir",
                    str(self.output_dir),
                    "--revision",
                    EXACT_REVISION,
                ]
            )
        self.assertEqual(missing_exit, 2)
        self.assertIn("unable to read calibration file", stderr.getvalue())
        self.assertFalse(self.output_dir.exists())

    def test_revision_is_validated_without_constructing_a_backend(self):
        with patch(
            "evaluation.answer.judge_backends.TransformersJudgeBackend"
        ) as backend_class:
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                exit_code = main(
                    [
                        "smoke-judge",
                        "--calibration",
                        str(FIXTURE),
                        "--output-dir",
                        str(self.output_dir),
                        "--revision",
                        "main",
                    ]
                )
        self.assertEqual(exit_code, 2)
        self.assertIn("40-character checkpoint commit hash", stderr.getvalue())
        backend_class.assert_not_called()
        self.assertFalse(self.output_dir.exists())

    def test_successful_cli_path_uses_lazy_backend_and_writes_outputs(self):
        class FakeTransformersBackend:
            instances = []

            def __init__(self, **configuration):
                self.configuration = configuration
                self.loaded = False
                self.__class__.instances.append(self)

            def load(self):
                self.loaded = True

            def generate(self, messages):
                return judge_response(5)

        with patch(
            "evaluation.answer.judge_backends.TransformersJudgeBackend",
            FakeTransformersBackend,
        ):
            exit_code = main(
                [
                    "smoke-judge",
                    "--calibration",
                    str(FIXTURE),
                    "--output-dir",
                    str(self.output_dir),
                    "--model-id",
                    "Qwen/Qwen3-8B",
                    "--revision",
                    EXACT_REVISION,
                    "--tokenizer-revision",
                    "d" * 40,
                    "--max-new-tokens",
                    "96",
                ]
            )
        self.assertEqual(exit_code, 0)
        self.assertEqual(len(FakeTransformersBackend.instances), 1)
        backend = FakeTransformersBackend.instances[0]
        self.assertTrue(backend.loaded)
        self.assertEqual(backend.configuration["revision"], EXACT_REVISION)
        self.assertEqual(backend.configuration["tokenizer_revision"], "d" * 40)
        self.assertEqual(backend.configuration["max_new_tokens"], 96)
        self.assertTrue((self.output_dir / "calibration_report.json").exists())
        self.assertEqual(
            self.read_json("calibration_manifest.json")["decoding"][
                "max_new_tokens"
            ],
            96,
        )

    def test_optional_backend_failure_returns_nonzero_without_outputs(self):
        class UnavailableBackend:
            def __init__(self, **kwargs):
                pass

            def load(self):
                raise RuntimeError("synthetic optional runtime unavailable")

        stderr = io.StringIO()
        with patch(
            "evaluation.answer.judge_backends.TransformersJudgeBackend",
            UnavailableBackend,
        ), contextlib.redirect_stderr(stderr):
            exit_code = main(
                [
                    "smoke-judge",
                    "--calibration",
                    str(FIXTURE),
                    "--output-dir",
                    str(self.output_dir),
                    "--model-id",
                    "Qwen/Qwen3-8B",
                    "--revision",
                    EXACT_REVISION,
                ]
            )
        self.assertEqual(exit_code, 1)
        self.assertIn("synthetic optional runtime unavailable", stderr.getvalue())
        self.assertFalse(self.output_dir.exists())


if __name__ == "__main__":
    unittest.main()
