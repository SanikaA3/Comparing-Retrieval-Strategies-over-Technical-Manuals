"""Offline end-to-end validation for the complete answer-evaluation pipeline."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from evaluation.answer.abstention import evaluate_abstentions
from evaluation.answer.evaluate_answers import evaluate_predictions, load_answer_questions
from evaluation.answer.llm_judge import (
    ERROR_TYPES,
    SCORE_LABELS,
    aggregate_judge_report,
)
from evaluation.answer.run_llm_judge import JudgeRunConfig, run_judge_batch


def structured_response(
    score=5,
    *,
    error_types=None,
    unsupported=False,
    rationale="Synthetic fake-backend judgment.",
):
    return json.dumps(
        {
            "score": score,
            "label": SCORE_LABELS[score],
            "error_types": list(error_types or []),
            "has_unsupported_claim": unsupported,
            "rationale": rationale,
        }
    )


class ScenarioBackend:
    """Deterministic fake backend keyed only by generated-answer sentinel text."""

    def __init__(self):
        self.calls = 0

    def generate(self, messages):
        self.calls += 1
        prompt = messages[-1]["content"]
        if "__MALFORMED_JUDGE__" in prompt:
            return "not JSON"
        if "__SCHEMA_INVALID__" in prompt:
            return '{"score": 5}'
        if '"generated_answer": "I cannot answer this question."' in prompt:
            return structured_response(1, error_types=["irrelevant"])
        if "The model requires 999 volts." in prompt:
            return structured_response(
                1,
                error_types=["wrong_model_specification", "wrong_value_or_unit"],
            )
        if "I am not sure." in prompt:
            return structured_response(2, error_types=["irrelevant"])
        return structured_response(5)


class FullPopulationOfflineValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions = load_answer_questions()
        cls.answerable = [q for q in cls.questions if q["answerable"]]
        cls.special_ids = {
            name: cls.answerable[index]["question_id"]
            for index, name in enumerate(
                (
                    "refusal",
                    "wrong_value",
                    "ambiguous",
                    "empty",
                    "failed",
                    "missing",
                    "malformed",
                    "schema_invalid",
                )
            )
        }

    def build_predictions(self):
        predictions = []
        for question in self.questions:
            question_id = question["question_id"]
            if question_id == self.special_ids["missing"]:
                continue
            answer = question["gt_answer_snippet"]
            success = True
            if not question["answerable"]:
                answer = "I cannot answer this question."
            elif question_id == self.special_ids["refusal"]:
                answer = "I cannot answer this question."
            elif question_id == self.special_ids["wrong_value"]:
                answer = "The model requires 999 volts."
            elif question_id == self.special_ids["ambiguous"]:
                answer = "I am not sure."
            elif question_id == self.special_ids["empty"]:
                answer = "  \n "
            elif question_id == self.special_ids["failed"]:
                answer = ""
                success = False
            elif question_id == self.special_ids["malformed"]:
                answer = "__MALFORMED_JUDGE__"
            elif question_id == self.special_ids["schema_invalid"]:
                answer = "__SCHEMA_INVALID__"
            predictions.append(
                {
                    "question_id": question_id,
                    "generated_answer": answer,
                    "generation_success": success,
                    "method": "synthetic-offline",
                    "retrieval_regime": "open-corpus",
                    "metadata": {"synthetic": True, "doc_id": question["doc"]},
                }
            )
        return predictions

    def test_full_pipeline_population_denominators_and_regression_preservation(self):
        lexical = evaluate_predictions(
            self.build_predictions(),
            questions=self.questions,
        )
        abstentions = evaluate_abstentions(lexical)
        before_judge = deepcopy(abstentions)

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "offline-judge.jsonl"
            backend = ScenarioBackend()
            judged = run_judge_batch(
                abstentions,
                backend=backend,
                config=JudgeRunConfig(
                    "Qwen/Qwen3-8B",
                    "synthetic-offline-no-model-revision",
                ),
                checkpoint_path=checkpoint,
            )

            self.assertEqual(len(judged), 595)
            for original, enriched in zip(before_judge, judged):
                for field, value in original.items():
                    self.assertEqual(enriched[field], value)

            by_id = {result["question_id"]: result for result in judged}
            expected_statuses = {
                "refusal": "complete",
                "wrong_value": "complete",
                "ambiguous": "complete",
                "empty": "skipped_empty_response",
                "failed": "skipped_generation_failure",
                "missing": "skipped_missing_prediction",
                "malformed": "invalid_json",
                "schema_invalid": "schema_error",
            }
            for name, status in expected_statuses.items():
                self.assertEqual(
                    by_id[self.special_ids[name]]["judge_evaluation"]["status"],
                    status,
                )

            self.assertEqual(
                by_id[self.special_ids["refusal"]]["abstention_evaluation"]["outcome"],
                "over_refusal",
            )
            self.assertEqual(
                by_id[self.special_ids["ambiguous"]]["abstention_evaluation"]["response_classification"],
                "ambiguous",
            )

            report = aggregate_judge_report(judged)
            self.assertEqual(len(report["experiments"]), 1)
            experiment = report["experiments"][0]
            overall = experiment["overall"]
            self.assertEqual(overall["counts"]["total_questions"], 595)
            self.assertEqual(overall["counts"]["gold_answerable"], 510)
            self.assertEqual(overall["counts"]["gold_unanswerable"], 85)
            self.assertEqual(overall["counts"]["eligible_judgments"], 507)
            self.assertEqual(overall["counts"]["completed_judgments"], 505)
            self.assertEqual(
                overall["quality"]["mean_score"]["denominator"],
                505,
            )
            self.assertEqual(
                overall["coverage"]["completion_rate"],
                {"value": 505 / 507, "numerator": 505, "denominator": 507},
            )
            self.assertEqual(
                overall["counts"]["status_counts"]["skipped_unanswerable"],
                85,
            )
            self.assertEqual(experiment["by_scoring"]["full"]["counts"]["total_questions"], 560)
            self.assertEqual(experiment["by_scoring"]["full"]["counts"]["gold_unanswerable"], 80)

            completed_manuals = {
                result["doc_id"]
                for result in judged
                if result["judge_evaluation"]["status"] == "complete"
            }
            self.assertEqual(
                experiment["manual_macro"]["mean_score"]["denominator"],
                len(completed_manuals),
            )
            self.assertEqual(
                (experiment["method"], experiment["retrieval_regime"]),
                ("synthetic-offline", "open-corpus"),
            )

            resumed_backend = ScenarioBackend()
            resumed = run_judge_batch(
                abstentions,
                backend=resumed_backend,
                config=JudgeRunConfig(
                    "Qwen/Qwen3-8B",
                    "synthetic-offline-no-model-revision",
                ),
                checkpoint_path=checkpoint,
            )
            self.assertEqual(resumed_backend.calls, 2)
            self.assertEqual(
                sum(
                    result["judge_evaluation"]["status"] == "complete"
                    for result in resumed
                ),
                505,
            )


class CalibrationFixtureTests(unittest.TestCase):
    def test_synthetic_calibration_fixture_is_balanced_and_reviewable(self):
        fixture = (
            Path(__file__).parents[1]
            / "evaluation"
            / "answer"
            / "judge_calibration_cases.jsonl"
        )
        cases = [json.loads(line) for line in fixture.read_text().splitlines()]
        self.assertEqual(len(cases), 20)
        self.assertEqual(len({case["case_id"] for case in cases}), 20)
        self.assertTrue(all(case["synthetic"] is True for case in cases))
        self.assertEqual(
            {
                score: sum(case["proposed_human_score"] == score for case in cases)
                for score in SCORE_LABELS
            },
            {score: 4 for score in SCORE_LABELS},
        )
        for case in cases:
            self.assertEqual(
                case["proposed_human_label"],
                SCORE_LABELS[case["proposed_human_score"]],
            )
            self.assertLessEqual(set(case["error_types"]), ERROR_TYPES)
            self.assertTrue(case["review_note"])
