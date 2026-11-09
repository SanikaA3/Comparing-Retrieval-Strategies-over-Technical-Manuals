"""Tests for batch answer-evaluation behavior."""

import unittest

from evaluation.answer.evaluate_answers import (
    aggregate_lexical_by,
    aggregate_lexical_report,
    aggregate_lexical_results,
    aggregate_manual_macro,
    evaluate_question,
    evaluate_predictions,
    index_predictions,
    load_answer_questions,
)


def make_question(**overrides):
    question = {
        "question_id": "manual_Q001",
        "question_text": "What voltage does the machine use?",
        "gt_answer_snippet": "120 volts",
        "doc": "manual",
        "category": "Specification Lookup",
        "answerable": True,
        "strict": True,
        "scoring": "full",
    }
    question.update(overrides)
    return question


def make_prediction(**overrides):
    prediction = {
        "question_id": "manual_Q001",
        "generated_answer": "The machine uses 120 volts.",
        "generation_success": True,
        "method": "B1",
        "retrieval_regime": "oracle-document",
    }
    prediction.update(overrides)
    return prediction


def make_result(score=1.0, **overrides):
    result = {
        "question_id": "manual_Q001",
        "doc_id": "manual",
        "category": "Specification Lookup",
        "answerable": True,
        "strict": True,
        "method": "B1",
        "retrieval_regime": "oracle-document",
        "generation_status": "success",
        "lexical_scores": {
            "exact_match": score,
            "contains_match": score,
            "rouge_l_precision": score,
            "rouge_l_recall": score,
            "rouge_l_f1": score,
            "token_f1": score,
        },
    }
    result.update(overrides)
    return result


class LoadAnswerQuestionsTests(unittest.TestCase):
    """Integration checks against the normalized benchmark questions."""

    @classmethod
    def setUpClass(cls):
        cls.questions = load_answer_questions()

    def test_loads_expected_answer_evaluation_population(self):
        self.assertEqual(len(self.questions), 595)

    def test_includes_only_answer_scoring_modes(self):
        self.assertEqual(
            {question["scoring"] for question in self.questions},
            {"full", "answers_only"},
        )

    def test_answerability_counts(self):
        answerable = sum(question["answerable"] for question in self.questions)
        unanswerable = sum(not question["answerable"] for question in self.questions)
        self.assertEqual(answerable, 510)
        self.assertEqual(unanswerable, 85)

    def test_strict_counts_among_answerable_questions(self):
        answerable = [
            question for question in self.questions if question["answerable"]
        ]
        strict = sum(question["strict"] for question in answerable)
        non_strict = sum(not question["strict"] for question in answerable)
        self.assertEqual(strict, 313)
        self.assertEqual(non_strict, 197)


class IndexPredictionsTests(unittest.TestCase):
    """Validation checks for one experiment's canonical predictions."""

    def test_indexes_valid_predictions_and_preserves_metadata(self):
        prediction = make_prediction(metadata={"retrieved_page": 7})
        indexed = index_predictions([prediction], {"manual_Q001"})
        self.assertEqual(indexed["manual_Q001"], prediction)

    def test_rejects_each_missing_required_field(self):
        for field in (
            "question_id",
            "generated_answer",
            "generation_success",
            "method",
            "retrieval_regime",
        ):
            with self.subTest(field=field):
                prediction = make_prediction()
                del prediction[field]
                with self.assertRaisesRegex(ValueError, "missing fields"):
                    index_predictions([prediction], {"manual_Q001"})

    def test_rejects_duplicate_question_ids(self):
        with self.assertRaisesRegex(ValueError, "duplicate prediction"):
            index_predictions(
                [make_prediction(), make_prediction()],
                {"manual_Q001"},
            )

    def test_rejects_unknown_question_ids(self):
        with self.assertRaisesRegex(ValueError, "unknown question_id"):
            index_predictions([make_prediction(question_id="unknown")], {"manual_Q001"})

    def test_rejects_invalid_field_types(self):
        invalid_values = {
            "question_id": 1,
            "generated_answer": None,
            "generation_success": 1,
            "method": None,
            "retrieval_regime": None,
            "metadata": [],
        }
        for field, value in invalid_values.items():
            with self.subTest(field=field):
                with self.assertRaises(TypeError):
                    index_predictions(
                        [make_prediction(**{field: value})],
                        {"manual_Q001"},
                    )


class EvaluateQuestionTests(unittest.TestCase):
    """Single-question scoring and generation-state checks."""

    def test_scores_successful_answerable_prediction(self):
        result = evaluate_question(make_question(), make_prediction())
        self.assertEqual(result["generation_status"], "success")
        self.assertEqual(result["lexical_scores"]["exact_match"], 0.0)
        self.assertEqual(result["lexical_scores"]["contains_match"], 1.0)
        self.assertIn("rouge_l_precision", result["lexical_scores"])
        self.assertIn("rouge_l_recall", result["lexical_scores"])
        self.assertIn("rouge_l_f1", result["lexical_scores"])
        self.assertIn("token_f1", result["lexical_scores"])

    def test_preserves_question_prediction_and_metadata_fields(self):
        metadata = {"retrieved_units": [{"unit_id": "manual:p7"}]}
        result = evaluate_question(
            make_question(strict=False, scoring="answers_only"),
            make_prediction(method="B2", retrieval_regime="oracle-context", metadata=metadata),
        )
        self.assertEqual(result["question_id"], "manual_Q001")
        self.assertEqual(result["doc_id"], "manual")
        self.assertEqual(result["category"], "Specification Lookup")
        self.assertFalse(result["strict"])
        self.assertEqual(result["scoring"], "answers_only")
        self.assertEqual(result["method"], "B2")
        self.assertEqual(result["retrieval_regime"], "oracle-context")
        self.assertEqual(result["metadata"], metadata)

    def test_unanswerable_prediction_is_not_scored_against_not_answered(self):
        question = make_question(
            gt_answer_snippet="Not Answered",
            category="Unanswerable",
            answerable=False,
            strict=False,
        )
        result = evaluate_question(question, make_prediction(generated_answer="Not Answered"))
        self.assertEqual(result["generation_status"], "success")
        self.assertIsNone(result["lexical_scores"])

    def test_failed_generation_has_no_lexical_scores(self):
        result = evaluate_question(
            make_question(),
            make_prediction(generated_answer="", generation_success=False),
        )
        self.assertEqual(result["generation_status"], "failed")
        self.assertFalse(result["generation_success"])
        self.assertIsNone(result["lexical_scores"])

    def test_missing_prediction_is_distinct_from_failure(self):
        result = evaluate_question(make_question(), None)
        self.assertEqual(result["generation_status"], "missing_prediction")
        self.assertIsNone(result["generated_answer"])
        self.assertIsNone(result["method"])
        self.assertIsNone(result["retrieval_regime"])
        self.assertIsNone(result["lexical_scores"])

    def test_successful_empty_answer_is_scored(self):
        result = evaluate_question(
            make_question(),
            make_prediction(generated_answer="", generation_success=True),
        )
        self.assertEqual(result["generation_status"], "success")
        self.assertTrue(result["generation_success"])
        self.assertEqual(
            result["lexical_scores"],
            {
                "exact_match": 0.0,
                "contains_match": 0.0,
                "rouge_l_precision": 0.0,
                "rouge_l_recall": 0.0,
                "rouge_l_f1": 0.0,
                "token_f1": 0.0,
            },
        )


class EvaluatePredictionsTests(unittest.TestCase):
    """Batch joining, filtering, completeness, and ordering checks."""

    def setUp(self):
        self.questions = [
            make_question(question_id="manual_Q001"),
            make_question(
                question_id="manual_Q002",
                gt_answer_snippet="press Start",
                strict=False,
            ),
        ]

    def test_shuffled_predictions_follow_question_order(self):
        predictions = [
            make_prediction(question_id="manual_Q002", generated_answer="press Start"),
            make_prediction(question_id="manual_Q001", generated_answer="120 volts"),
        ]
        results = evaluate_predictions(predictions, questions=self.questions)
        self.assertEqual(
            [result["question_id"] for result in results],
            ["manual_Q001", "manual_Q002"],
        )
        self.assertEqual(results[0]["generated_answer"], "120 volts")
        self.assertEqual(results[1]["generated_answer"], "press Start")

    def test_partial_batch_marks_missing_prediction(self):
        results = evaluate_predictions(
            [make_prediction(question_id="manual_Q002")],
            questions=self.questions,
        )
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["generation_status"], "missing_prediction")
        self.assertEqual(results[1]["generation_status"], "success")

    def test_require_complete_accepts_complete_batch(self):
        predictions = [
            make_prediction(question_id="manual_Q001"),
            make_prediction(question_id="manual_Q002"),
        ]
        results = evaluate_predictions(
            predictions,
            questions=self.questions,
            require_complete=True,
        )
        self.assertEqual(len(results), 2)
        self.assertTrue(all(result["generation_status"] == "success" for result in results))

    def test_require_complete_reports_missing_count_and_example_ids(self):
        with self.assertRaisesRegex(
            ValueError,
            r"missing predictions for 2 eligible questions; "
            r"example IDs: manual_Q001, manual_Q002",
        ):
            evaluate_predictions(
                [],
                questions=self.questions,
                require_complete=True,
            )

    def test_duplicate_predictions_are_rejected_before_scoring(self):
        with self.assertRaisesRegex(ValueError, "duplicate prediction"):
            evaluate_predictions(
                [make_prediction(), make_prediction()],
                questions=self.questions,
            )

    def test_unknown_predictions_are_rejected_before_scoring(self):
        with self.assertRaisesRegex(ValueError, "unknown question_id"):
            evaluate_predictions(
                [make_prediction(question_id="unknown")],
                questions=self.questions,
            )

    def test_provided_questions_use_answer_scoring_filter(self):
        questions = [
            make_question(question_id="manual_Q001", scoring="full"),
            make_question(question_id="manual_Q002", scoring="answers_only"),
            make_question(question_id="manual_Q003", scoring="none"),
        ]
        predictions = [
            make_prediction(question_id="manual_Q001"),
            make_prediction(question_id="manual_Q002"),
        ]
        results = evaluate_predictions(predictions, questions=questions)
        self.assertEqual(
            [result["question_id"] for result in results],
            ["manual_Q001", "manual_Q002"],
        )

    def test_prediction_for_excluded_question_is_unknown(self):
        questions = [make_question(question_id="manual_Q003", scoring="none")]
        with self.assertRaisesRegex(ValueError, "unknown question_id"):
            evaluate_predictions(
                [make_prediction(question_id="manual_Q003")],
                questions=questions,
            )

    def test_failed_generation_is_not_marked_missing(self):
        predictions = [
            make_prediction(
                question_id="manual_Q001",
                generated_answer="",
                generation_success=False,
                metadata={"error": "timeout"},
            )
        ]
        results = evaluate_predictions(predictions, questions=self.questions)
        self.assertEqual(results[0]["generation_status"], "failed")
        self.assertEqual(results[0]["method"], "B1")
        self.assertEqual(results[0]["retrieval_regime"], "oracle-document")
        self.assertEqual(results[0]["metadata"], {"error": "timeout"})
        self.assertIsNone(results[0]["lexical_scores"])
        self.assertEqual(results[1]["generation_status"], "missing_prediction")


class AggregateLexicalResultsTests(unittest.TestCase):
    """Core lexical means and diagnostic denominator checks."""

    def test_averages_successful_answerable_results(self):
        aggregate = aggregate_lexical_results(
            [
                make_result(question_id="q1", score=1.0),
                make_result(question_id="q2", score=0.5),
            ]
        )
        for metric in aggregate["lexical"].values():
            self.assertEqual(metric["mean"], 0.75)
            self.assertEqual(metric["denominator"], 2)
        self.assertEqual(aggregate["counts"]["scored_answers"], 2)

    def test_excludes_unanswerable_failed_and_missing_results(self):
        aggregate = aggregate_lexical_results(
            [
                make_result(question_id="scored", score=1.0),
                make_result(
                    question_id="unanswerable",
                    answerable=False,
                    strict=False,
                    lexical_scores=None,
                ),
                make_result(
                    question_id="failed",
                    generation_status="failed",
                    lexical_scores=None,
                ),
                make_result(
                    question_id="missing",
                    generation_status="missing_prediction",
                    lexical_scores=None,
                    method=None,
                    retrieval_regime=None,
                ),
            ]
        )
        self.assertEqual(
            aggregate["counts"],
            {
                "total_eligible": 4,
                "answerable": 3,
                "unanswerable": 1,
                "successful_generations": 2,
                "failed_generations": 1,
                "missing_predictions": 1,
                "scored_answers": 1,
            },
        )
        self.assertEqual(aggregate["lexical"]["exact_match"]["mean"], 1.0)
        self.assertEqual(aggregate["lexical"]["exact_match"]["denominator"], 1)

    def test_zero_scores_are_not_confused_with_no_scores(self):
        aggregate = aggregate_lexical_results([make_result(score=0.0)])
        self.assertEqual(aggregate["lexical"]["token_f1"]["mean"], 0.0)
        self.assertEqual(aggregate["lexical"]["token_f1"]["denominator"], 1)

    def test_empty_group_reports_none_with_zero_denominator(self):
        aggregate = aggregate_lexical_results([])
        self.assertEqual(aggregate["counts"]["total_eligible"], 0)
        self.assertEqual(aggregate["counts"]["scored_answers"], 0)
        for metric in aggregate["lexical"].values():
            self.assertIsNone(metric["mean"])
            self.assertEqual(metric["denominator"], 0)

    def test_missing_metric_is_rejected(self):
        result = make_result()
        del result["lexical_scores"]["token_f1"]
        with self.assertRaisesRegex(ValueError, "missing lexical metrics: token_f1"):
            aggregate_lexical_results([result])


class GroupedLexicalAggregationTests(unittest.TestCase):
    """Grouped, strictness, experiment, and manual-macro checks."""

    def test_groups_by_supported_preserved_fields(self):
        results = [
            make_result(
                question_id="q1",
                category="Specification Lookup",
                doc_id="manual_a",
                method="B1",
                retrieval_regime="oracle-document",
            ),
            make_result(
                question_id="q2",
                category="Safety Information Lookup",
                doc_id="manual_b",
                method="B2",
                retrieval_regime="oracle-context",
            ),
        ]
        self.assertEqual(
            set(aggregate_lexical_by(results, "category")),
            {"Specification Lookup", "Safety Information Lookup"},
        )
        self.assertEqual(
            set(aggregate_lexical_by(results, "doc_id")),
            {"manual_a", "manual_b"},
        )
        self.assertEqual(set(aggregate_lexical_by(results, "method")), {"B1", "B2"})
        self.assertEqual(
            set(aggregate_lexical_by(results, "retrieval_regime")),
            {"oracle-document", "oracle-context"},
        )

    def test_strict_report_excludes_unanswerable_from_non_strict(self):
        results = [
            make_result(question_id="strict", strict=True, score=1.0),
            make_result(question_id="non_strict", strict=False, score=0.0),
            make_result(
                question_id="unanswerable",
                answerable=False,
                strict=False,
                category="Unanswerable",
                lexical_scores=None,
            ),
        ]
        experiment = aggregate_lexical_report(results)["experiments"][0]
        self.assertEqual(
            experiment["by_strict"]["strict"]["counts"]["total_eligible"],
            1,
        )
        self.assertEqual(
            experiment["by_strict"]["non_strict"]["counts"]["total_eligible"],
            1,
        )
        self.assertEqual(
            experiment["by_strict"]["strict"]["lexical"]["exact_match"]["mean"],
            1.0,
        )
        self.assertEqual(
            experiment["by_strict"]["non_strict"]["lexical"]["exact_match"]["mean"],
            0.0,
        )

    def test_manual_macro_differs_from_question_weighted_average(self):
        results = [
            make_result(question_id="a1", doc_id="manual_a", score=1.0),
            make_result(question_id="a2", doc_id="manual_a", score=1.0),
            make_result(question_id="a3", doc_id="manual_a", score=1.0),
            make_result(question_id="b1", doc_id="manual_b", score=0.0),
        ]
        weighted = aggregate_lexical_results(results)
        macro = aggregate_manual_macro(results)
        self.assertEqual(weighted["lexical"]["exact_match"]["mean"], 0.75)
        self.assertEqual(weighted["lexical"]["exact_match"]["denominator"], 4)
        self.assertEqual(macro["lexical"]["exact_match"]["mean"], 0.5)
        self.assertEqual(macro["lexical"]["exact_match"]["denominator"], 2)
        self.assertEqual(macro["manual_count"], 2)
        self.assertEqual(macro["scored_manual_count"], 2)

    def test_manual_macro_ignores_manuals_with_no_scored_answers(self):
        results = [
            make_result(question_id="a1", doc_id="manual_a", score=1.0),
            make_result(
                question_id="b1",
                doc_id="manual_b",
                generation_status="failed",
                lexical_scores=None,
            ),
        ]
        macro = aggregate_manual_macro(results)
        self.assertEqual(macro["manual_count"], 2)
        self.assertEqual(macro["scored_manual_count"], 1)
        self.assertEqual(macro["lexical"]["exact_match"]["mean"], 1.0)
        self.assertEqual(macro["lexical"]["exact_match"]["denominator"], 1)

    def test_empty_manual_macro_reports_none(self):
        macro = aggregate_manual_macro([])
        self.assertEqual(macro["manual_count"], 0)
        self.assertEqual(macro["scored_manual_count"], 0)
        for metric in macro["lexical"].values():
            self.assertIsNone(metric["mean"])
            self.assertEqual(metric["denominator"], 0)

    def test_report_separates_method_and_regime_pairs(self):
        results = [
            make_result(
                question_id="b1_oracle",
                method="B1",
                retrieval_regime="oracle-document",
                score=1.0,
            ),
            make_result(
                question_id="b1_open",
                method="B1",
                retrieval_regime="open-corpus",
                score=0.5,
            ),
            make_result(
                question_id="b2_oracle",
                method="B2",
                retrieval_regime="oracle-context",
                score=0.0,
            ),
        ]
        reports = aggregate_lexical_report(results)["experiments"]
        self.assertEqual(len(reports), 3)
        by_experiment = {
            (report["method"], report["retrieval_regime"]): report
            for report in reports
        }
        self.assertEqual(
            by_experiment[("B1", "oracle-document")]["overall"]["lexical"]
            ["exact_match"]["mean"],
            1.0,
        )
        self.assertEqual(
            by_experiment[("B1", "open-corpus")]["overall"]["lexical"]
            ["exact_match"]["mean"],
            0.5,
        )
        self.assertEqual(
            by_experiment[("B2", "oracle-context")]["overall"]["lexical"]
            ["exact_match"]["mean"],
            0.0,
        )

    def test_final_report_rejects_incomplete_development_batch(self):
        results = [
            make_result(question_id="complete"),
            make_result(
                question_id="missing",
                method=None,
                retrieval_regime=None,
                generation_status="missing_prediction",
                lexical_scores=None,
            ),
        ]
        with self.assertRaisesRegex(
            ValueError,
            r"cannot build final report with 1 missing predictions; "
            r"example IDs: missing",
        ):
            aggregate_lexical_report(results)


class FullCorpusLexicalPipelineTests(unittest.TestCase):
    """End-to-end checks over all 595 answer-evaluation questions."""

    @classmethod
    def setUpClass(cls):
        cls.questions = load_answer_questions()

        def predictions(answer_for, *, success=True, method="synthetic"):
            return [
                {
                    "question_id": question["question_id"],
                    "generated_answer": answer_for(question),
                    "generation_success": success,
                    "method": method,
                    "retrieval_regime": "none",
                }
                for question in cls.questions
            ]

        cls.identity_results = evaluate_predictions(
            predictions(lambda question: question["gt_answer_snippet"]),
            questions=cls.questions,
            require_complete=True,
        )
        cls.wrapped_results = evaluate_predictions(
            predictions(
                lambda question: (
                    f"According to the manual, {question['gt_answer_snippet']}"
                ),
                method="synthetic-wrapped",
            ),
            questions=cls.questions,
            require_complete=True,
        )
        cls.incorrect_results = evaluate_predictions(
            predictions(lambda _question: "zzzxxyyqqq", method="synthetic-incorrect"),
            questions=cls.questions,
            require_complete=True,
        )
        cls.failed_results = evaluate_predictions(
            predictions(lambda _question: "", success=False, method="synthetic-failed"),
            questions=cls.questions,
            require_complete=True,
        )

    def test_answerable_and_unanswerable_score_presence(self):
        scored = [
            result
            for result in self.identity_results
            if result["lexical_scores"] is not None
        ]
        unscored = [
            result
            for result in self.identity_results
            if result["lexical_scores"] is None
        ]
        self.assertEqual(len(self.identity_results), 595)
        self.assertEqual(len(scored), 510)
        self.assertEqual(len(unscored), 85)
        self.assertTrue(all(result["answerable"] for result in scored))
        self.assertTrue(all(not result["answerable"] for result in unscored))

    def test_identity_predictions_score_one_on_every_metric(self):
        aggregate = aggregate_lexical_results(self.identity_results)
        for metric in aggregate["lexical"].values():
            self.assertEqual(metric["mean"], 1.0)
            self.assertEqual(metric["denominator"], 510)

    def test_wrapped_references_are_contained_but_not_exact(self):
        aggregate = aggregate_lexical_results(self.wrapped_results)
        self.assertEqual(aggregate["lexical"]["exact_match"]["mean"], 0.0)
        self.assertEqual(aggregate["lexical"]["contains_match"]["mean"], 1.0)
        self.assertEqual(aggregate["lexical"]["rouge_l_recall"]["mean"], 1.0)
        self.assertEqual(aggregate["lexical"]["exact_match"]["denominator"], 510)

    def test_incorrect_predictions_score_zero_on_every_metric(self):
        aggregate = aggregate_lexical_results(self.incorrect_results)
        for metric in aggregate["lexical"].values():
            self.assertEqual(metric["mean"], 0.0)
            self.assertEqual(metric["denominator"], 510)

    def test_failed_predictions_are_unscored(self):
        aggregate = aggregate_lexical_results(self.failed_results)
        self.assertEqual(aggregate["counts"]["failed_generations"], 595)
        self.assertEqual(aggregate["counts"]["scored_answers"], 0)
        for metric in aggregate["lexical"].values():
            self.assertIsNone(metric["mean"])
            self.assertEqual(metric["denominator"], 0)

    def test_strict_and_non_strict_denominators(self):
        report = aggregate_lexical_report(self.identity_results)["experiments"][0]
        self.assertEqual(
            report["by_strict"]["strict"]["counts"]["scored_answers"],
            313,
        )
        self.assertEqual(
            report["by_strict"]["non_strict"]["counts"]["scored_answers"],
            197,
        )

    def test_category_and_manual_denominators(self):
        report = aggregate_lexical_report(self.identity_results)["experiments"][0]
        self.assertEqual(len(report["by_category"]), 7)
        for category, aggregate in report["by_category"].items():
            self.assertEqual(aggregate["counts"]["total_eligible"], 85)
            expected_scored = 0 if category == "Unanswerable" else 85
            self.assertEqual(aggregate["counts"]["scored_answers"], expected_scored)

        self.assertEqual(len(report["by_manual"]), 17)
        for aggregate in report["by_manual"].values():
            self.assertEqual(aggregate["counts"]["total_eligible"], 35)
            self.assertEqual(aggregate["counts"]["scored_answers"], 30)
        self.assertEqual(report["manual_macro"]["scored_manual_count"], 17)
        self.assertEqual(
            report["manual_macro"]["lexical"]["exact_match"]["denominator"],
            17,
        )

    def test_full_experiments_remain_separated(self):
        open_corpus_results = [
            {
                **result,
                "method": "B1",
                "retrieval_regime": "open-corpus",
            }
            for result in self.incorrect_results
        ]
        oracle_results = [
            {
                **result,
                "method": "B2",
                "retrieval_regime": "oracle-context",
            }
            for result in self.identity_results
        ]
        reports = aggregate_lexical_report(
            open_corpus_results + oracle_results
        )["experiments"]
        self.assertEqual(len(reports), 2)
        by_experiment = {
            (report["method"], report["retrieval_regime"]): report
            for report in reports
        }
        self.assertEqual(
            by_experiment[("B1", "open-corpus")]["overall"]["lexical"]
            ["exact_match"]["mean"],
            0.0,
        )
        self.assertEqual(
            by_experiment[("B2", "oracle-context")]["overall"]["lexical"]
            ["exact_match"]["mean"],
            1.0,
        )


if __name__ == "__main__":
    unittest.main()
