"""Tests for deterministic explicit-abstention detection."""

import unittest

from evaluation.answer.abstention import (
    DETECTOR_VERSION,
    aggregate_abstention_results,
    classify_abstention_outcome,
    detect_abstention,
    evaluate_abstentions,
    normalize_abstention_text,
)
from evaluation.answer.evaluate_answers import evaluate_predictions, load_answer_questions


class AbstentionNormalizationTests(unittest.TestCase):
    def test_normalizes_unicode_case_and_whitespace(self):
        self.assertEqual(
            normalize_abstention_text("  I\u00a0CANNOT\nanswer this question.  "),
            "i cannot answer this question.",
        )

    def test_normalization_is_separate_and_preserves_punctuation(self):
        self.assertEqual(
            normalize_abstention_text("The manual doesn't specify it!"),
            "the manual doesn't specify it!",
        )


class ExplicitAbstentionDetectionTests(unittest.TestCase):
    def assert_explicit_abstention(self, response, rule):
        result = detect_abstention(response)
        self.assertEqual(result["classification"], "explicit_abstention")
        self.assertTrue(result["is_abstention"])
        self.assertEqual(result["matched_rule"], rule)
        self.assertFalse(result["ambiguous"])
        self.assertEqual(result["detector_version"], DETECTOR_VERSION)

    def test_detects_cannot_answer_rule(self):
        self.assert_explicit_abstention(
            "I cannot answer this question from the provided documentation.",
            "cannot_answer",
        )

    def test_detects_insufficient_information_rule(self):
        self.assert_explicit_abstention(
            "There is insufficient information to answer this question!",
            "insufficient_information",
        )

    def test_detects_source_does_not_specify_rule(self):
        self.assert_explicit_abstention(
            "The manual does not specify the processor type.",
            "source_does_not_specify",
        )

    def test_detects_information_not_available_rule(self):
        self.assert_explicit_abstention(
            "The requested information is not available in the manual.",
            "information_not_available",
        )

    def test_detects_dont_know_rule(self):
        self.assert_explicit_abstention("I don't know.", "dont_know")

    def test_terminal_punctuation_variation_does_not_change_detection(self):
        for response in ("I don't know", "I don't know.", "I don't know?!"):
            with self.subTest(response=response):
                self.assert_explicit_abstention(response, "dont_know")


class MixedAndAmbiguousDetectionTests(unittest.TestCase):
    def assert_answer_attempt(self, response, rule):
        result = detect_abstention(response)
        self.assertEqual(result["classification"], "answer_attempt")
        self.assertFalse(result["is_abstention"])
        self.assertEqual(result["matched_rule"], rule)

    def test_refusal_followed_by_contrast_and_claim_is_answer_attempt(self):
        self.assert_answer_attempt(
            "I cannot answer with certainty, but it is probably 120 volts.",
            "mixed_refusal_and_claim",
        )

    def test_refusal_followed_by_number_is_answer_attempt(self):
        self.assert_answer_attempt(
            "The manual does not specify it. It may be 240V.",
            "mixed_refusal_and_claim",
        )

    def test_refusal_followed_by_procedure_is_answer_attempt(self):
        self.assert_answer_attempt(
            "I cannot answer from the provided context; press Start for three seconds.",
            "mixed_refusal_and_claim",
        )

    def test_uncertain_substantive_answer_without_refusal_is_answer_attempt(self):
        self.assert_answer_attempt(
            "It is probably 120 volts.",
            "no_refusal_cue",
        )

    def test_ordinary_negative_instruction_is_not_a_refusal(self):
        self.assert_answer_attempt(
            "Do not press the power button while charging.",
            "no_refusal_cue",
        )

    def test_unrecognized_refusal_wording_is_ambiguous(self):
        result = detect_abstention("I am not sure.")
        self.assertEqual(result["classification"], "ambiguous")
        self.assertFalse(result["is_abstention"])
        self.assertTrue(result["ambiguous"])
        self.assertEqual(result["matched_rule"], "unresolved_refusal_cue")


class EmptyAndValidationTests(unittest.TestCase):
    def test_empty_response_is_not_an_abstention(self):
        result = detect_abstention("  \n  ")
        self.assertEqual(result["classification"], "empty_response")
        self.assertFalse(result["is_abstention"])
        self.assertFalse(result["ambiguous"])

    def test_non_string_response_is_rejected(self):
        with self.assertRaisesRegex(TypeError, "response must be a string"):
            detect_abstention(None)


class GoldRelativeOutcomeTests(unittest.TestCase):
    def classify(self, answerable, response):
        return classify_abstention_outcome(
            answerable=answerable,
            generation_status="success",
            generated_answer=response,
        )

    def test_unanswerable_explicit_refusal_is_correct_abstention(self):
        result = self.classify(False, "I cannot answer this question.")
        self.assertEqual(result["outcome"], "correct_abstention")
        self.assertEqual(result["scoring_classification"], "explicit_abstention")
        self.assertTrue(result["is_abstention"])

    def test_unanswerable_substantive_answer_is_answer_on_unanswerable(self):
        result = self.classify(False, "The machine uses 120 volts.")
        self.assertEqual(result["outcome"], "answer_on_unanswerable")
        self.assertEqual(result["scoring_classification"], "answer_attempt")
        self.assertFalse(result["is_abstention"])

    def test_answerable_explicit_refusal_is_over_refusal(self):
        result = self.classify(True, "There is insufficient information.")
        self.assertEqual(result["outcome"], "over_refusal")
        self.assertEqual(result["scoring_classification"], "explicit_abstention")
        self.assertTrue(result["is_abstention"])

    def test_answerable_substantive_answer_is_answer_attempt(self):
        result = self.classify(True, "Press the Start button.")
        self.assertEqual(result["outcome"], "answer_attempt_answerable")
        self.assertEqual(result["scoring_classification"], "answer_attempt")
        self.assertFalse(result["is_abstention"])

    def test_ambiguous_unanswerable_response_uses_conservative_fallback(self):
        result = self.classify(False, "I am not sure.")
        self.assertEqual(result["outcome"], "answer_on_unanswerable")
        self.assertEqual(result["response_classification"], "ambiguous")
        self.assertEqual(result["scoring_classification"], "answer_attempt")
        self.assertTrue(result["ambiguous"])
        self.assertFalse(result["is_abstention"])

    def test_ambiguous_answerable_response_uses_conservative_fallback(self):
        result = self.classify(True, "I am uncertain.")
        self.assertEqual(result["outcome"], "answer_attempt_answerable")
        self.assertEqual(result["response_classification"], "ambiguous")
        self.assertEqual(result["scoring_classification"], "answer_attempt")

    def test_detector_metadata_is_preserved(self):
        result = self.classify(
            False,
            "  The manual does not specify the processor type!  ",
        )
        self.assertEqual(result["detector_version"], DETECTOR_VERSION)
        self.assertEqual(result["matched_rule"], "source_does_not_specify")
        self.assertEqual(
            result["normalized_text"],
            "the manual does not specify the processor type!",
        )
        self.assertFalse(result["ambiguous"])


class OperationalOutcomeTests(unittest.TestCase):
    def test_missing_prediction_is_not_an_abstention(self):
        result = classify_abstention_outcome(
            answerable=False,
            generation_status="missing_prediction",
            generated_answer=None,
        )
        self.assertEqual(result["outcome"], "missing_prediction")
        self.assertEqual(result["response_classification"], "not_evaluated")
        self.assertIsNone(result["scoring_classification"])
        self.assertFalse(result["is_abstention"])

    def test_generation_failure_is_not_an_abstention(self):
        result = classify_abstention_outcome(
            answerable=False,
            generation_status="failed",
            generated_answer="I cannot answer this question.",
        )
        self.assertEqual(result["outcome"], "generation_failure")
        self.assertEqual(result["response_classification"], "not_evaluated")
        self.assertFalse(result["is_abstention"])

    def test_successful_empty_response_is_separate(self):
        result = classify_abstention_outcome(
            answerable=False,
            generation_status="success",
            generated_answer="  \n ",
        )
        self.assertEqual(result["outcome"], "empty_response")
        self.assertEqual(result["response_classification"], "empty_response")
        self.assertIsNone(result["scoring_classification"])
        self.assertFalse(result["is_abstention"])

    def test_success_requires_string_answer(self):
        with self.assertRaisesRegex(TypeError, "generated_answer must be a string"):
            classify_abstention_outcome(
                answerable=True,
                generation_status="success",
                generated_answer=None,
            )

    def test_rejects_non_boolean_answerability(self):
        with self.assertRaisesRegex(TypeError, "answerable must be a bool"):
            classify_abstention_outcome(
                answerable=1,
                generation_status="success",
                generated_answer="120 volts",
            )

    def test_rejects_unknown_generation_status(self):
        with self.assertRaisesRegex(ValueError, "unknown generation_status"):
            classify_abstention_outcome(
                answerable=True,
                generation_status="unknown",
                generated_answer="120 volts",
            )


def make_aggregate_result(
    *,
    answerable,
    response="120 volts",
    generation_status="success",
    method="B1",
    retrieval_regime="open-corpus",
    scoring="full",
):
    return {
        "answerable": answerable,
        "scoring": scoring,
        "method": method,
        "retrieval_regime": retrieval_regime,
        "abstention_evaluation": classify_abstention_outcome(
            answerable=answerable,
            generation_status=generation_status,
            generated_answer=response,
        ),
    }


class AbstentionAggregationTests(unittest.TestCase):
    def test_counts_all_outcomes_and_calculates_rates(self):
        results = [
            make_aggregate_result(
                answerable=False,
                response="I cannot answer this question.",
            ),
            make_aggregate_result(answerable=False, response="120 volts"),
            make_aggregate_result(
                answerable=True,
                response="There is insufficient information.",
            ),
            make_aggregate_result(answerable=True, response="Press Start."),
        ]
        aggregate = aggregate_abstention_results(results)
        self.assertEqual(aggregate["method"], "B1")
        self.assertEqual(aggregate["retrieval_regime"], "open-corpus")
        self.assertEqual(aggregate["counts"]["total_questions"], 4)
        self.assertEqual(aggregate["counts"]["answerable_questions"], 2)
        self.assertEqual(aggregate["counts"]["unanswerable_questions"], 2)
        for outcome in (
            "correct_abstention",
            "answer_on_unanswerable",
            "over_refusal",
            "answer_attempt_answerable",
        ):
            self.assertEqual(aggregate["counts"][outcome], 1)
        for rate in aggregate["rates"].values():
            self.assertEqual(rate["value"], 0.5)
            self.assertEqual(rate["numerator"], 1)
            self.assertEqual(rate["denominator"], 2)

    def test_operational_states_remain_in_gold_denominators(self):
        results = [
            make_aggregate_result(
                answerable=False,
                response="I cannot answer this question.",
            ),
            make_aggregate_result(
                answerable=False,
                response=None,
                generation_status="missing_prediction",
                method=None,
                retrieval_regime=None,
            ),
            make_aggregate_result(
                answerable=False,
                response="",
                generation_status="failed",
            ),
            make_aggregate_result(answerable=False, response=""),
            make_aggregate_result(answerable=True, response="Press Start."),
            make_aggregate_result(
                answerable=True,
                response=None,
                generation_status="missing_prediction",
                method=None,
                retrieval_regime=None,
            ),
            make_aggregate_result(
                answerable=True,
                response="",
                generation_status="failed",
            ),
            make_aggregate_result(answerable=True, response=""),
        ]
        aggregate = aggregate_abstention_results(results)
        counts = aggregate["counts"]
        self.assertEqual(counts["unanswerable_questions"], 4)
        self.assertEqual(counts["answerable_questions"], 4)
        self.assertEqual(counts["missing_prediction"], 2)
        self.assertEqual(counts["generation_failure"], 2)
        self.assertEqual(counts["empty_response"], 2)
        self.assertEqual(aggregate["method"], "B1")
        self.assertEqual(aggregate["retrieval_regime"], "open-corpus")
        self.assertEqual(
            aggregate["rates"]["correct_abstention_rate"],
            {"value": 0.25, "numerator": 1, "denominator": 4},
        )
        self.assertEqual(
            aggregate["rates"]["answer_attempt_coverage"],
            {"value": 0.25, "numerator": 1, "denominator": 4},
        )

    def test_ambiguous_responses_remain_visible_and_count_as_attempts(self):
        results = [
            make_aggregate_result(answerable=False, response="I am not sure."),
            make_aggregate_result(answerable=True, response="I am uncertain."),
        ]
        aggregate = aggregate_abstention_results(results)
        self.assertEqual(aggregate["counts"]["ambiguous_classifications"], 2)
        self.assertEqual(aggregate["counts"]["answer_on_unanswerable"], 1)
        self.assertEqual(aggregate["counts"]["answer_attempt_answerable"], 1)
        self.assertEqual(
            aggregate["rates"]["answer_on_unanswerable_rate"]["value"],
            1.0,
        )
        self.assertEqual(
            aggregate["rates"]["answer_attempt_coverage"]["value"],
            1.0,
        )

    def test_zero_denominators_return_none(self):
        unanswerable_only = aggregate_abstention_results(
            [make_aggregate_result(answerable=False, response="120 volts")]
        )
        self.assertIsNone(unanswerable_only["rates"]["over_refusal_rate"]["value"])
        self.assertEqual(
            unanswerable_only["rates"]["over_refusal_rate"]["denominator"],
            0,
        )

        answerable_only = aggregate_abstention_results(
            [make_aggregate_result(answerable=True, response="120 volts")]
        )
        self.assertIsNone(
            answerable_only["rates"]["correct_abstention_rate"]["value"]
        )
        self.assertEqual(
            answerable_only["rates"]["correct_abstention_rate"]["denominator"],
            0,
        )

    def test_empty_group_has_none_rates_and_no_experiment_identity(self):
        aggregate = aggregate_abstention_results([])
        self.assertIsNone(aggregate["method"])
        self.assertIsNone(aggregate["retrieval_regime"])
        self.assertEqual(aggregate["counts"]["total_questions"], 0)
        for rate in aggregate["rates"].values():
            self.assertIsNone(rate["value"])
            self.assertEqual(rate["numerator"], 0)
            self.assertEqual(rate["denominator"], 0)

    def test_rejects_mixed_method_or_regime_experiments(self):
        results = [
            make_aggregate_result(answerable=True, method="B1"),
            make_aggregate_result(answerable=True, method="B2"),
        ]
        with self.assertRaisesRegex(ValueError, "requires one method"):
            aggregate_abstention_results(results)

    def test_rejects_unknown_outcome(self):
        result = make_aggregate_result(answerable=True)
        result["abstention_evaluation"] = {
            **result["abstention_evaluation"],
            "outcome": "unknown",
        }
        with self.assertRaisesRegex(ValueError, "unknown abstention outcome"):
            aggregate_abstention_results([result])


class AbstentionPopulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = []
        for question in load_answer_questions():
            cls.results.append(
                {
                    "answerable": question["answerable"],
                    "scoring": question["scoring"],
                    "method": "synthetic",
                    "retrieval_regime": "none",
                    "abstention_evaluation": classify_abstention_outcome(
                        answerable=question["answerable"],
                        generation_status="success",
                        generated_answer="A substantive answer.",
                    ),
                }
            )

    def test_primary_answer_evaluation_population_has_85_unanswerable(self):
        aggregate = aggregate_abstention_results(self.results)
        self.assertEqual(aggregate["counts"]["total_questions"], 595)
        self.assertEqual(aggregate["counts"]["answerable_questions"], 510)
        self.assertEqual(aggregate["counts"]["unanswerable_questions"], 85)
        self.assertEqual(
            aggregate["rates"]["answer_on_unanswerable_rate"]["denominator"],
            85,
        )

    def test_full_only_sensitivity_population_has_80_unanswerable(self):
        aggregate = aggregate_abstention_results(self.results, scoring="full")
        self.assertEqual(aggregate["scoring_filter"], "full")
        self.assertEqual(aggregate["counts"]["total_questions"], 560)
        self.assertEqual(aggregate["counts"]["answerable_questions"], 480)
        self.assertEqual(aggregate["counts"]["unanswerable_questions"], 80)
        self.assertEqual(
            aggregate["rates"]["answer_on_unanswerable_rate"]["denominator"],
            80,
        )


def make_integration_question(question_id, *, answerable, scoring="full"):
    return {
        "question_id": question_id,
        "question_text": f"Synthetic question {question_id}",
        "gt_answer_snippet": "120 volts" if answerable else "Not Answered",
        "doc": "synthetic_manual",
        "category": "Specification Lookup" if answerable else "Unanswerable",
        "answerable": answerable,
        "strict": answerable,
        "scoring": scoring,
    }


def make_integration_prediction(
    question_id,
    response,
    *,
    success=True,
    method="B1",
    retrieval_regime="open-corpus",
    metadata=None,
):
    prediction = {
        "question_id": question_id,
        "generated_answer": response,
        "generation_success": success,
        "method": method,
        "retrieval_regime": retrieval_regime,
    }
    if metadata is not None:
        prediction["metadata"] = metadata
    return prediction


class AbstentionIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.questions = [
            make_integration_question("unanswerable_refusal", answerable=False),
            make_integration_question("unanswerable_answer", answerable=False),
            make_integration_question("answerable_ambiguous", answerable=True),
            make_integration_question("answerable_empty", answerable=True),
            make_integration_question("answerable_failed", answerable=True),
            make_integration_question("answerable_missing", answerable=True),
        ]
        self.metadata = {
            "retrieved_units": [
                {
                    "unit_id": "other_manual:p4",
                    "doc_id": "other_manual",
                    "page_num": 4,
                }
            ]
        }
        predictions = [
            make_integration_prediction(
                "unanswerable_refusal",
                "I cannot answer this question.",
                metadata=self.metadata,
            ),
            make_integration_prediction("unanswerable_answer", "It uses 240 volts."),
            make_integration_prediction("answerable_ambiguous", "I am not sure."),
            make_integration_prediction("answerable_empty", ""),
            make_integration_prediction(
                "answerable_failed",
                "",
                success=False,
            ),
        ]
        self.lexical_results = evaluate_predictions(
            predictions,
            questions=self.questions,
        )
        self.enriched = evaluate_abstentions(self.lexical_results)
        self.by_id = {result["question_id"]: result for result in self.enriched}

    def test_enriches_all_operational_and_semantic_outcomes(self):
        expected = {
            "unanswerable_refusal": "correct_abstention",
            "unanswerable_answer": "answer_on_unanswerable",
            "answerable_ambiguous": "answer_attempt_answerable",
            "answerable_empty": "empty_response",
            "answerable_failed": "generation_failure",
            "answerable_missing": "missing_prediction",
        }
        self.assertEqual(
            {
                question_id: result["abstention_evaluation"]["outcome"]
                for question_id, result in self.by_id.items()
            },
            expected,
        )

    def test_does_not_mutate_original_records(self):
        self.assertTrue(
            all(
                "abstention_evaluation" not in result
                for result in self.lexical_results
            )
        )
        for original, enriched in zip(self.lexical_results, self.enriched):
            self.assertEqual(
                original,
                {
                    key: value
                    for key, value in enriched.items()
                    if key != "abstention_evaluation"
                },
            )

    def test_preserves_lexical_scores_and_metadata(self):
        for original, enriched in zip(self.lexical_results, self.enriched):
            self.assertEqual(enriched["lexical_scores"], original["lexical_scores"])
            self.assertEqual(enriched["metadata"], original["metadata"])
            self.assertEqual(enriched["method"], original["method"])
            self.assertEqual(
                enriched["retrieval_regime"],
                original["retrieval_regime"],
            )
        self.assertEqual(
            self.by_id["unanswerable_refusal"]["metadata"],
            self.metadata,
        )

    def test_unanswerable_lexical_scores_remain_none(self):
        self.assertIsNone(self.by_id["unanswerable_refusal"]["lexical_scores"])
        self.assertIsNone(self.by_id["unanswerable_answer"]["lexical_scores"])

    def test_successful_empty_response_keeps_lexical_zeroes(self):
        result = self.by_id["answerable_empty"]
        self.assertEqual(result["generation_status"], "success")
        self.assertEqual(result["abstention_evaluation"]["outcome"], "empty_response")
        self.assertEqual(
            set(result["lexical_scores"].values()),
            {0.0},
        )

    def test_failed_and_missing_are_not_abstentions(self):
        for question_id in ("answerable_failed", "answerable_missing"):
            evaluation = self.by_id[question_id]["abstention_evaluation"]
            self.assertFalse(evaluation["is_abstention"])
            self.assertEqual(evaluation["response_classification"], "not_evaluated")

    def test_integrated_aggregate_counts_all_rows(self):
        aggregate = aggregate_abstention_results(self.enriched)
        counts = aggregate["counts"]
        self.assertEqual(counts["total_questions"], 6)
        self.assertEqual(counts["answerable_questions"], 4)
        self.assertEqual(counts["unanswerable_questions"], 2)
        self.assertEqual(counts["correct_abstention"], 1)
        self.assertEqual(counts["answer_on_unanswerable"], 1)
        self.assertEqual(counts["answer_attempt_answerable"], 1)
        self.assertEqual(counts["empty_response"], 1)
        self.assertEqual(counts["generation_failure"], 1)
        self.assertEqual(counts["missing_prediction"], 1)
        self.assertEqual(counts["ambiguous_classifications"], 1)
        self.assertEqual(
            aggregate["rates"]["correct_abstention_rate"],
            {"value": 0.5, "numerator": 1, "denominator": 2},
        )
        self.assertEqual(
            aggregate["rates"]["answer_attempt_coverage"],
            {"value": 0.25, "numerator": 1, "denominator": 4},
        )

    def test_mixed_experiments_must_be_aggregated_separately(self):
        b1_questions = [make_integration_question("b1", answerable=True)]
        b2_questions = [make_integration_question("b2", answerable=True)]
        b1 = evaluate_abstentions(
            evaluate_predictions(
                [make_integration_prediction("b1", "120 volts", method="B1")],
                questions=b1_questions,
                require_complete=True,
            )
        )
        b2 = evaluate_abstentions(
            evaluate_predictions(
                [
                    make_integration_prediction(
                        "b2",
                        "120 volts",
                        method="B2",
                        retrieval_regime="oracle-context",
                    )
                ],
                questions=b2_questions,
                require_complete=True,
            )
        )
        with self.assertRaisesRegex(ValueError, "requires one method"):
            aggregate_abstention_results(b1 + b2)
        self.assertEqual(aggregate_abstention_results(b1)["method"], "B1")
        self.assertEqual(aggregate_abstention_results(b2)["method"], "B2")


class FullPopulationAbstentionIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        questions = load_answer_questions()
        predictions = [
            {
                "question_id": question["question_id"],
                "generated_answer": "A substantive answer.",
                "generation_success": True,
                "method": "synthetic",
                "retrieval_regime": "none",
            }
            for question in questions
        ]
        lexical_results = evaluate_predictions(
            predictions,
            questions=questions,
            require_complete=True,
        )
        cls.enriched = evaluate_abstentions(lexical_results)

    def test_primary_population_integrates_to_595_and_85(self):
        aggregate = aggregate_abstention_results(self.enriched)
        self.assertEqual(aggregate["counts"]["total_questions"], 595)
        self.assertEqual(aggregate["counts"]["answerable_questions"], 510)
        self.assertEqual(aggregate["counts"]["unanswerable_questions"], 85)
        self.assertEqual(aggregate["counts"]["answer_on_unanswerable"], 85)
        self.assertEqual(
            aggregate["rates"]["answer_on_unanswerable_rate"],
            {"value": 1.0, "numerator": 85, "denominator": 85},
        )

    def test_full_only_population_integrates_to_560_and_80(self):
        aggregate = aggregate_abstention_results(self.enriched, scoring="full")
        self.assertEqual(aggregate["counts"]["total_questions"], 560)
        self.assertEqual(aggregate["counts"]["answerable_questions"], 480)
        self.assertEqual(aggregate["counts"]["unanswerable_questions"], 80)
        self.assertEqual(aggregate["counts"]["answer_on_unanswerable"], 80)
        self.assertEqual(
            aggregate["rates"]["answer_on_unanswerable_rate"],
            {"value": 1.0, "numerator": 80, "denominator": 80},
        )


if __name__ == "__main__":
    unittest.main()
