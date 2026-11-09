"""Tests for the TechManualQA lexical answer metrics."""

import unittest

from rouge_score import rouge_scorer

from evaluation.answer.lexical_metrics import (
    contains_match,
    exact_match,
    rouge_l_f1,
    rouge_l_scores,
    token_f1,
)


_AUTHORS_ROUGE_SCORER = rouge_scorer.RougeScorer(
    ["rougeL"],
    use_stemmer=True,
)


class ExactMatchTests(unittest.TestCase):
    """Exact-match cases derived from the benchmark authors' normalization."""

    def test_identical_answers_match(self):
        self.assertEqual(exact_match("120 volts", "120 volts"), 1.0)

    def test_case_and_surrounding_whitespace_are_ignored(self):
        self.assertEqual(exact_match("120 volts", "  120 VOLTS\n"), 1.0)

    def test_punctuation_is_preserved(self):
        self.assertEqual(exact_match("120 volts", "120 volts."), 0.0)

    def test_internal_whitespace_is_preserved(self):
        self.assertEqual(exact_match("120 volts", "120  volts"), 0.0)

    def test_longer_prediction_is_not_an_exact_match(self):
        self.assertEqual(
            exact_match("120 volts", "The machine operates at 120 volts"),
            0.0,
        )

    def test_completely_incorrect_answer_does_not_match(self):
        self.assertEqual(exact_match("120 volts", "240 volts"), 0.0)

    def test_two_empty_strings_match_like_the_authors_implementation(self):
        self.assertEqual(exact_match("", ""), 1.0)


class ContainsMatchTests(unittest.TestCase):
    """Contains-match cases derived from the benchmark authors' check."""

    def test_identical_answers_match(self):
        self.assertEqual(contains_match("120 volts", "120 volts"), 1.0)

    def test_longer_prediction_containing_reference_matches(self):
        self.assertEqual(
            contains_match("120 volts", "The machine operates at 120 volts."),
            1.0,
        )

    def test_case_and_surrounding_whitespace_are_ignored(self):
        self.assertEqual(
            contains_match("  120 VOLTS ", "The machine uses 120 volts"),
            1.0,
        )

    def test_reference_punctuation_must_be_present(self):
        self.assertEqual(contains_match("120 volts.", "It uses 120 volts"), 0.0)

    def test_prediction_punctuation_after_reference_still_matches(self):
        self.assertEqual(contains_match("120 volts", "It uses 120 volts."), 1.0)

    def test_partial_reference_does_not_match(self):
        self.assertEqual(contains_match("120 volts", "It uses 120"), 0.0)

    def test_completely_incorrect_answer_does_not_match(self):
        self.assertEqual(contains_match("120 volts", "It uses 240 volts"), 0.0)

    def test_empty_reference_matches_any_prediction_like_python_substring_check(self):
        self.assertEqual(contains_match("", "Any prediction"), 1.0)

    def test_empty_reference_matches_empty_prediction(self):
        self.assertEqual(contains_match("", ""), 1.0)


class RougeLTests(unittest.TestCase):
    """ROUGE-L cases cross-checked against the authors' configured scorer."""

    def assert_matches_authors_scorer(self, reference, prediction):
        expected = _AUTHORS_ROUGE_SCORER.score(reference, prediction)["rougeL"]
        actual = rouge_l_scores(reference, prediction)
        self.assertAlmostEqual(actual["rouge_l_precision"], expected.precision)
        self.assertAlmostEqual(actual["rouge_l_recall"], expected.recall)
        self.assertAlmostEqual(actual["rouge_l_f1"], expected.fmeasure)
        self.assertAlmostEqual(rouge_l_f1(reference, prediction), expected.fmeasure)
        return actual

    def test_identical_answers_score_one(self):
        scores = self.assert_matches_authors_scorer("press the button", "press the button")
        self.assertEqual(scores["rouge_l_precision"], 1.0)
        self.assertEqual(scores["rouge_l_recall"], 1.0)
        self.assertEqual(scores["rouge_l_f1"], 1.0)

    def test_partial_overlap_uses_lcs_precision_recall_and_f1(self):
        scores = self.assert_matches_authors_scorer(
            "press and hold the button",
            "press the button",
        )
        self.assertAlmostEqual(scores["rouge_l_precision"], 1.0)
        self.assertAlmostEqual(scores["rouge_l_recall"], 3 / 5)
        self.assertAlmostEqual(scores["rouge_l_f1"], 0.75)

    def test_word_order_differences_reduce_lcs(self):
        ordered = rouge_l_f1("open close lock", "open close lock")
        reordered = rouge_l_f1("open close lock", "lock close open")
        self.assert_matches_authors_scorer("open close lock", "lock close open")
        self.assertLess(reordered, ordered)
        self.assertAlmostEqual(reordered, 1 / 3)

    def test_stemming_matches_inflectional_variants(self):
        scores = self.assert_matches_authors_scorer(
            "operate the machine",
            "operating the machine",
        )
        self.assertEqual(scores["rouge_l_f1"], 1.0)

    def test_punctuation_follows_rouge_score_tokenization(self):
        scores = self.assert_matches_authors_scorer(
            "Press the button.",
            "Press the button!",
        )
        self.assertEqual(scores["rouge_l_f1"], 1.0)

    def test_two_empty_strings_score_zero(self):
        scores = self.assert_matches_authors_scorer("", "")
        self.assertEqual(scores["rouge_l_precision"], 0.0)
        self.assertEqual(scores["rouge_l_recall"], 0.0)
        self.assertEqual(scores["rouge_l_f1"], 0.0)

    def test_empty_reference_scores_zero(self):
        scores = self.assert_matches_authors_scorer("", "some prediction")
        self.assertEqual(scores["rouge_l_f1"], 0.0)

    def test_empty_prediction_scores_zero(self):
        scores = self.assert_matches_authors_scorer("some reference", "")
        self.assertEqual(scores["rouge_l_f1"], 0.0)


def authors_token_f1(reference, prediction):
    """Reference behavior from the benchmark authors' qa_benchmark.py."""
    reference_tokens = set(reference.strip().lower().split())
    prediction_tokens = set(prediction.strip().lower().split())
    if not reference_tokens or not prediction_tokens:
        return 0.0
    common_tokens = reference_tokens & prediction_tokens
    precision = len(common_tokens) / len(prediction_tokens)
    recall = len(common_tokens) / len(reference_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


class TokenF1Tests(unittest.TestCase):
    """Token-F1 cases cross-checked against the authors' implementation."""

    def assert_matches_authors_function(self, reference, prediction):
        self.assertAlmostEqual(
            token_f1(reference, prediction),
            authors_token_f1(reference, prediction),
        )

    def test_identical_answers_score_one(self):
        self.assert_matches_authors_function("press the button", "press the button")
        self.assertEqual(token_f1("press the button", "press the button"), 1.0)

    def test_partial_overlap_gets_partial_credit(self):
        reference = "press and hold"
        prediction = "press hold now"
        self.assert_matches_authors_function(reference, prediction)
        self.assertAlmostEqual(token_f1(reference, prediction), 2 / 3)

    def test_word_order_does_not_matter(self):
        reference = "open close lock"
        prediction = "lock open close"
        self.assert_matches_authors_function(reference, prediction)
        self.assertEqual(token_f1(reference, prediction), 1.0)

    def test_duplicate_tokens_are_discarded_by_sets(self):
        reference = "press button button button"
        prediction = "button press"
        self.assert_matches_authors_function(reference, prediction)
        self.assertEqual(token_f1(reference, prediction), 1.0)

    def test_punctuation_remains_attached_to_tokens(self):
        reference = "press the button"
        prediction = "press the button."
        self.assert_matches_authors_function(reference, prediction)
        self.assertAlmostEqual(token_f1(reference, prediction), 2 / 3)

    def test_capitalization_and_surrounding_whitespace_are_ignored(self):
        reference = "press the button"
        prediction = "  PRESS THE BUTTON\n"
        self.assert_matches_authors_function(reference, prediction)
        self.assertEqual(token_f1(reference, prediction), 1.0)

    def test_completely_different_answers_score_zero(self):
        reference = "120 volts"
        prediction = "incorrect response"
        self.assert_matches_authors_function(reference, prediction)
        self.assertEqual(token_f1(reference, prediction), 0.0)

    def test_empty_reference_scores_zero(self):
        self.assert_matches_authors_function("", "some prediction")
        self.assertEqual(token_f1("", "some prediction"), 0.0)

    def test_empty_prediction_scores_zero(self):
        self.assert_matches_authors_function("some reference", "")
        self.assertEqual(token_f1("some reference", ""), 0.0)

    def test_two_empty_strings_score_zero(self):
        self.assert_matches_authors_function("", "")
        self.assertEqual(token_f1("", ""), 0.0)


if __name__ == "__main__":
    unittest.main()
