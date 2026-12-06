"""Tests for the answer driver: registration, replay and reporting.

Generation is not covered here -- it needs the pinned 8B generator on a GPU.
What is covered is everything that decides whether the reported numbers mean
what the baseline rows mean.
"""

import json
import tempfile
import unittest
from pathlib import Path

import evaluate_baselines
import run_baselines
import run_m2_m4_answers as driver


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def answer_row(question_id, *, rouge, token, judge_score, answerable=True,
               status="complete", abstention=False):
    """A per-question record shaped like the evaluator's own output."""
    return {
        "question_id": question_id,
        "answerable": answerable,
        "generation_status": "success",
        "generated_answer": "I cannot answer this question." if abstention else "an answer",
        "lexical_scores": {"rouge_l_f1": rouge, "token_f1": token},
        "judge_evaluation": {"status": status, "score": judge_score},
        "abstention_evaluation": {
            "is_abstention": abstention, "ambiguous": False,
            "response_classification": "explicit_abstention" if abstention else "answer",
            "scoring_classification": "explicit_abstention" if abstention else "answer",
        },
    }


class RegisterTest(unittest.TestCase):
    def setUp(self):
        self.experiments = dict(run_baselines.EXPERIMENTS)
        self.common_only = set(evaluate_baselines.COMMON_ONLY)
        self.addCleanup(self.restore)

    def restore(self):
        run_baselines.EXPERIMENTS.clear()
        run_baselines.EXPERIMENTS.update(self.experiments)
        evaluate_baselines.COMMON_ONLY.clear()
        evaluate_baselines.COMMON_ONLY.update(self.common_only)

    def test_baselines_are_not_left_in_the_registry(self):
        driver.register()
        self.assertEqual(set(run_baselines.EXPERIMENTS), set(driver.RETRIEVAL))

    def test_method_and_regime_match_what_generation_writes(self):
        driver.register()
        for name, (label, _) in driver.RETRIEVAL.items():
            self.assertEqual(run_baselines.EXPERIMENTS[name], (label, "open-corpus"))

    def test_every_condition_is_scored_on_the_common_population_only(self):
        driver.register()
        self.assertLessEqual(set(driver.RETRIEVAL), evaluate_baselines.COMMON_ONLY)
        # B2's own entry must survive; it is the rule this reuses.
        self.assertIn("b2", evaluate_baselines.COMMON_ONLY)

    def test_registration_is_idempotent(self):
        driver.register()
        driver.register()
        self.assertEqual(set(run_baselines.EXPERIMENTS), set(driver.RETRIEVAL))

    def test_labels_are_distinct_so_predictions_cannot_be_confused(self):
        labels = [label for label, _ in driver.RETRIEVAL.values()]
        self.assertEqual(len(labels), len(set(labels)))


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.by_id = {"q1": {"question_id": "q1", "question_text": "how?"},
                      "q2": {"question_id": "q2", "question_text": "why?"}}

    def test_ranking_is_truncated_to_top_k(self):
        write_jsonl(self.folder / "predictions.jsonl",
                    [{"question_id": "q1", "ranked_unit_ids": ["a", "b", "c", "d"]}])
        self.assertEqual(driver.replay(self.folder, self.by_id, 2), {"how?": ["a", "b"]})

    def test_questions_outside_the_eligible_set_are_dropped(self):
        write_jsonl(self.folder / "predictions.jsonl",
                    [{"question_id": "q1", "ranked_unit_ids": ["a"]},
                     {"question_id": "unknown", "ranked_unit_ids": ["b"]}])
        self.assertEqual(driver.replay(self.folder, self.by_id, 5), {"how?": ["a"]})

    def test_a_missing_run_is_a_clear_error_not_an_empty_replay(self):
        with self.assertRaises(SystemExit) as caught:
            driver.replay(self.folder / "absent", self.by_id, 5)
        self.assertIn("retrieval stage", str(caught.exception))


class RetrievalRecallTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        write_jsonl(self.folder / "per_question.jsonl", [
            {"question_id": "q1", "status": "evaluated", "recall_at_5": 1.0},
            {"question_id": "q2", "status": "evaluated", "recall_at_5": 0.0},
            {"question_id": "q3", "status": "skipped", "recall_at_5": None},
        ])

    def test_skipped_questions_are_excluded_rather_than_scored_zero(self):
        self.assertEqual(driver.retrieval_recall(self.folder, None), (0.5, 2))

    def test_a_subset_restricts_both_the_mean_and_the_count(self):
        self.assertEqual(driver.retrieval_recall(self.folder, {"q1"}), (1.0, 1))

    def test_an_empty_subset_reports_no_score_rather_than_zero(self):
        self.assertEqual(driver.retrieval_recall(self.folder, {"absent"}), (None, 0))


class AnswerScoresTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())

    def write(self, rows):
        write_jsonl(self.folder / "per_question.jsonl", rows)

    def test_unanswerable_rows_stay_out_of_every_mean(self):
        self.write([answer_row("q1", rouge=0.4, token=0.5, judge_score=5),
                    answer_row("q2", rouge=0.0, token=0.0, judge_score=None,
                               answerable=False, status="skipped_unanswerable")])
        scores = driver.answer_scores(self.folder, None)
        self.assertEqual((scores["n"], scores["n_judged"]), (1, 1))
        self.assertAlmostEqual(scores["rouge_l"], 0.4)
        self.assertAlmostEqual(scores["pass_pct"], 100.0)

    def test_an_explicit_refusal_is_corrected_to_a_failing_score(self):
        # The judge scored this 5; the baselines' rule rewrites an unambiguous
        # refusal of an answerable question to 1, so the Pass% must be 0.
        self.write([answer_row("q1", rouge=0.1, token=0.1, judge_score=5, abstention=True)])
        self.assertEqual(driver.answer_scores(self.folder, None)["pass_pct"], 0.0)

    def test_an_incomplete_judgment_leaves_the_denominator_not_the_score(self):
        self.write([answer_row("q1", rouge=0.2, token=0.2, judge_score=4),
                    answer_row("q2", rouge=0.2, token=0.2, judge_score=None,
                               status="inference_error")])
        scores = driver.answer_scores(self.folder, None)
        self.assertEqual((scores["n"], scores["n_judged"]), (2, 1))
        self.assertEqual(scores["pass_pct"], 100.0)

    def test_pass_percent_is_none_when_nothing_was_judged(self):
        self.write([answer_row("q1", rouge=0.2, token=0.2, judge_score=None,
                               status="inference_error")])
        self.assertIsNone(driver.answer_scores(self.folder, None)["pass_pct"])

    def test_threshold_is_four_out_of_five(self):
        self.write([answer_row("q1", rouge=0.1, token=0.1, judge_score=3),
                    answer_row("q2", rouge=0.1, token=0.1, judge_score=4)])
        self.assertEqual(driver.answer_scores(self.folder, None)["pass_pct"], 50.0)


class RefusalRuleTest(unittest.TestCase):
    def test_the_rule_comes_from_the_baselines_script(self):
        corrected_score, threshold = driver.refusal_rule()
        self.assertEqual(threshold, 4)
        row = answer_row("q1", rouge=0.1, token=0.1, judge_score=5, abstention=True)
        self.assertEqual(corrected_score(row), (1, True))
        kept = answer_row("q2", rouge=0.1, token=0.1, judge_score=5)
        self.assertEqual(corrected_score(kept), (5, False))


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.retrieval = {name: (label, self.root / name)
                          for name, (label, _) in driver.RETRIEVAL.items()}
        for _, folder in self.retrieval.values():
            write_jsonl(folder / "per_question.jsonl",
                        [{"question_id": "q1", "status": "evaluated", "recall_at_5": 1.0}])
        self.saved = driver.RETRIEVAL
        driver.RETRIEVAL = self.retrieval
        self.addCleanup(setattr, driver, "RETRIEVAL", self.saved)

    def test_retrieval_is_reported_before_any_answers_exist(self):
        # The point of the guard: step 6 finishes long before the GPU work does.
        driver.report(self.root / "run")


if __name__ == "__main__":
    unittest.main()
