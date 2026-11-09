"""Tests for LLM-judge score aggregation and grouped reporting."""

import json
import unittest
from copy import deepcopy

from evaluation.answer.llm_judge import (
    ERROR_TYPES,
    JUDGE_STATUSES,
    aggregate_judge_by,
    aggregate_judge_manual_macro,
    aggregate_judge_report,
    aggregate_judge_results,
)


def make_result(
    *,
    question_id="q1",
    score=5,
    status="complete",
    answerable=True,
    generation_status="success",
    generated_answer="answer",
    method="B1",
    retrieval_regime="open-corpus",
    doc_id="manual-a",
    category="Specification Lookup",
    strict=True,
    scoring="full",
    error_types=None,
    unsupported=False,
):
    evaluation = {
        "status": status,
        "score": score if status == "complete" else None,
        "prompt_version": "qwen3-answer-judge-v1-provisional",
        "schema_version": "answer-judge-output-v1",
    }
    if status == "complete":
        evaluation.update(
            {
                "label": "unused-by-aggregate",
                "error_types": list(error_types or []),
                "has_unsupported_claim": unsupported,
                "rationale": "Mock rationale.",
            }
        )
    return {
        "question_id": question_id,
        "question_text": "Question?",
        "reference_answer": "reference",
        "generated_answer": generated_answer,
        "doc_id": doc_id,
        "category": category,
        "answerable": answerable,
        "strict": strict,
        "scoring": scoring,
        "method": method,
        "retrieval_regime": retrieval_regime,
        "generation_status": generation_status,
        "generation_success": generation_status == "success",
        "lexical_scores": {"exact_match": 1.0} if answerable else None,
        "metadata": {"retrieved_page": 3},
        "abstention_evaluation": {"outcome": "answer_attempt_answerable"},
        "judge_evaluation": evaluation,
    }


class JudgeCoreAggregationTests(unittest.TestCase):
    def test_arithmetic_distribution_pass_rate_and_coverage(self):
        results = [
            make_result(question_id="q1", score=1),
            make_result(question_id="q2", score=4),
            make_result(question_id="q3", score=5),
            make_result(question_id="q4", status="inference_error"),
        ]
        aggregate = aggregate_judge_results(results)
        self.assertEqual(aggregate["method"], "B1")
        self.assertEqual(aggregate["retrieval_regime"], "open-corpus")
        self.assertEqual(
            aggregate["quality"]["mean_score"],
            {"value": 10 / 3, "denominator": 3},
        )
        self.assertEqual(
            aggregate["quality"]["score_distribution"],
            {"1": 1, "2": 0, "3": 0, "4": 1, "5": 1},
        )
        self.assertEqual(
            aggregate["quality"]["pass_rate"],
            {"value": 2 / 3, "numerator": 2, "denominator": 3},
        )
        self.assertEqual(
            aggregate["coverage"]["completion_rate"],
            {"value": 0.75, "numerator": 3, "denominator": 4},
        )

    def test_configurable_pass_threshold(self):
        results = [make_result(question_id="q1", score=3), make_result(question_id="q2", score=4)]
        aggregate = aggregate_judge_results(results, pass_threshold=3)
        self.assertEqual(aggregate["pass_threshold"], 3)
        self.assertEqual(
            aggregate["quality"]["pass_rate"],
            {"value": 1.0, "numerator": 2, "denominator": 2},
        )
        for invalid in (0, 6, True, 4.0):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "pass_threshold"):
                    aggregate_judge_results(results, pass_threshold=invalid)

    def test_empty_group_returns_none_means_and_rates(self):
        aggregate = aggregate_judge_results([])
        self.assertEqual(
            aggregate["quality"]["mean_score"],
            {"value": None, "denominator": 0},
        )
        self.assertEqual(
            aggregate["quality"]["pass_rate"],
            {"value": None, "numerator": 0, "denominator": 0},
        )
        self.assertEqual(
            aggregate["coverage"]["completion_rate"],
            {"value": None, "numerator": 0, "denominator": 0},
        )

    def test_all_status_counts_and_gold_eligibility_remain_distinct(self):
        results = [make_result(question_id="complete", status="complete")]
        results.extend(
            [
                make_result(
                    question_id="unanswerable",
                    status="skipped_unanswerable",
                    answerable=False,
                    generated_answer="answer",
                ),
                make_result(
                    question_id="missing",
                    status="skipped_missing_prediction",
                    generation_status="missing_prediction",
                    generated_answer=None,
                    method=None,
                    retrieval_regime=None,
                ),
                make_result(
                    question_id="failed",
                    status="skipped_generation_failure",
                    generation_status="failed",
                    generated_answer="",
                ),
                make_result(
                    question_id="empty",
                    status="skipped_empty_response",
                    generated_answer="   ",
                ),
                make_result(question_id="inference", status="inference_error"),
                make_result(question_id="json", status="invalid_json"),
                make_result(question_id="schema", status="schema_error"),
            ]
        )
        aggregate = aggregate_judge_results(results)
        counts = aggregate["counts"]
        self.assertEqual(counts["total_questions"], 8)
        self.assertEqual(counts["gold_answerable"], 7)
        self.assertEqual(counts["gold_unanswerable"], 1)
        self.assertEqual(counts["eligible_judgments"], 4)
        self.assertEqual(counts["completed_judgments"], 1)
        self.assertEqual(counts["status_counts"], {status: 1 for status in JUDGE_STATUSES})

    def test_error_types_and_unsupported_claims_are_counted(self):
        results = [
            make_result(
                question_id="q1",
                score=2,
                error_types=["wrong_fact", "unsupported_claim"],
                unsupported=True,
            ),
            make_result(
                question_id="q2",
                score=3,
                error_types=["wrong_fact", "missing_critical_step"],
            ),
        ]
        diagnostics = aggregate_judge_results(results)["diagnostics"]
        self.assertEqual(diagnostics["unsupported_claims"], 1)
        self.assertEqual(diagnostics["error_type_counts"]["wrong_fact"], 2)
        self.assertEqual(diagnostics["error_type_counts"]["unsupported_claim"], 1)
        self.assertEqual(diagnostics["error_type_counts"]["missing_critical_step"], 1)
        self.assertEqual(set(diagnostics["error_type_counts"]), ERROR_TYPES)

    def test_completed_scores_are_validated(self):
        invalid_cases = [
            make_result(score=0),
            make_result(score=True),
            make_result(error_types=["unknown"]),
            make_result(unsupported="yes"),
            make_result(
                answerable=False,
                status="complete",
            ),
        ]
        for result in invalid_cases:
            with self.subTest(result=result):
                with self.assertRaises(ValueError):
                    aggregate_judge_results([result])

    def test_input_is_not_mutated_and_output_is_json_serializable(self):
        results = [make_result()]
        original = deepcopy(results)
        aggregate = aggregate_judge_results(results)
        self.assertEqual(results, original)
        json.dumps(aggregate)


class JudgeGroupedAggregationTests(unittest.TestCase):
    def test_manual_macro_weights_manuals_equally(self):
        results = [
            make_result(question_id="a1", doc_id="a", score=5),
            make_result(question_id="a2", doc_id="a", score=5),
            make_result(question_id="b1", doc_id="b", score=1),
        ]
        weighted = aggregate_judge_results(results)["quality"]["mean_score"]["value"]
        macro = aggregate_judge_manual_macro(results)
        self.assertEqual(weighted, 11 / 3)
        self.assertEqual(
            macro["mean_score"],
            {"value": 3.0, "denominator": 2},
        )
        self.assertEqual(macro["completed_manual_count"], 2)

    def test_manual_macro_ignores_manuals_without_completed_scores(self):
        results = [
            make_result(doc_id="a", score=5),
            make_result(doc_id="b", status="inference_error"),
        ]
        macro = aggregate_judge_manual_macro(results)
        self.assertEqual(macro["manual_count"], 2)
        self.assertEqual(macro["completed_manual_count"], 1)
        self.assertEqual(macro["mean_score"], {"value": 5.0, "denominator": 1})
        self.assertEqual(
            aggregate_judge_manual_macro([])["mean_score"],
            {"value": None, "denominator": 0},
        )

    def test_generic_grouping_supports_category_manual_and_scoring(self):
        results = [
            make_result(question_id="q1", category="A", doc_id="m1", scoring="full"),
            make_result(
                question_id="q2",
                category="B",
                doc_id="m2",
                scoring="answers_only",
            ),
        ]
        self.assertEqual(set(aggregate_judge_by(results, "category")), {"A", "B"})
        self.assertEqual(set(aggregate_judge_by(results, "doc_id")), {"m1", "m2"})
        self.assertEqual(
            set(aggregate_judge_by(results, "scoring")),
            {"full", "answers_only"},
        )

    def test_report_stratifies_strictness_and_scoring_modes(self):
        results = [
            make_result(question_id="strict", strict=True, scoring="full", score=5),
            make_result(
                question_id="non-strict",
                strict=False,
                scoring="answers_only",
                score=3,
            ),
            make_result(
                question_id="unanswerable",
                strict=False,
                answerable=False,
                status="skipped_unanswerable",
                scoring="full",
            ),
        ]
        experiment = aggregate_judge_report(results)["experiments"][0]
        self.assertEqual(
            experiment["by_strict"]["strict"]["counts"]["gold_answerable"],
            1,
        )
        self.assertEqual(
            experiment["by_strict"]["non_strict"]["counts"]["gold_answerable"],
            1,
        )
        self.assertEqual(
            experiment["by_scoring"]["full"]["counts"]["total_questions"],
            2,
        )
        self.assertEqual(
            experiment["by_scoring"]["answers_only"]["counts"]["total_questions"],
            1,
        )

    def test_core_rejects_mixed_experiments_and_report_separates_them(self):
        results = [
            make_result(method="B1", retrieval_regime="open-corpus"),
            make_result(
                question_id="q2",
                method="M1",
                retrieval_regime="oracle-document",
            ),
        ]
        with self.assertRaisesRegex(ValueError, "requires one"):
            aggregate_judge_results(results)
        report = aggregate_judge_report(results)
        identities = {
            (experiment["method"], experiment["retrieval_regime"])
            for experiment in report["experiments"]
        }
        self.assertEqual(
            identities,
            {("B1", "open-corpus"), ("M1", "oracle-document")},
        )

    def test_unidentified_rows_are_ambiguous_across_multiple_experiments(self):
        results = [
            make_result(method="B1", retrieval_regime="open-corpus"),
            make_result(
                question_id="q2",
                method="M1",
                retrieval_regime="open-corpus",
            ),
            make_result(
                question_id="missing",
                method=None,
                retrieval_regime=None,
                generation_status="missing_prediction",
                generated_answer=None,
                status="skipped_missing_prediction",
            ),
        ]
        with self.assertRaisesRegex(ValueError, "without experiment identity"):
            aggregate_judge_report(results)
