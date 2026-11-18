"""Fixture-based checks for honest baseline summaries and population isolation."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from summarize_baselines import (
    CONDITIONS, LEXICAL, SummaryError, build_summary, main, render_markdown,
    write_summary,
)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def rate(numerator, denominator):
    return {"value": numerator / denominator if denominator else None,
            "numerator": numerator, "denominator": denominator}


def make_reports(root, condition, population, *, failed=0, missing=0, score=0.5):
    method, regime = CONDITIONS[condition]
    scope = "full-answerable" if population == "common" else "primary"
    expected, answerable, unanswerable = (480, 480, 0) if population == "common" else (595, 510, 85)
    success = expected - failed - missing
    # These fixtures assign any generation errors to answerable questions.
    scored = max(0, answerable - failed - missing)
    folder = root / "evaluation" / condition / population
    identity = {"method": method, "retrieval_regime": regime, "population": scope}
    save(folder / "evaluation_manifest.json", {
        **identity, "expected_predictions": expected,
        "submitted_predictions": expected - missing,
        "successful_generations": success, "failed_generations": failed,
        "missing_predictions": missing, "evaluation_complete": missing == 0,
        # The upstream evaluator may mark failures as a completed evaluation;
        # the baseline summary must nevertheless mark generation failures.
        "official_report_ready": missing == 0,
        "population_question_ids_sha256": ("a" if population == "common" else "b") * 64,
    })
    save(folder / "lexical_report.json", {
        **identity,
        "overall": {
            "counts": {"total_eligible": expected, "answerable": answerable,
                       "unanswerable": unanswerable, "successful_generations": success,
                       "failed_generations": failed, "missing_predictions": missing,
                       "scored_answers": scored},
            "lexical": {name: {"mean": score if scored else None, "denominator": scored}
                        for name in LEXICAL},
        },
    })
    save(folder / "abstention_report.json", {
        **identity,
        "primary": {
            "counts": {"total_questions": expected, "answerable_questions": answerable,
                       "unanswerable_questions": unanswerable},
            "rates": {"correct_abstention_rate": rate(unanswerable, unanswerable),
                      "answer_on_unanswerable_rate": rate(0, unanswerable),
                      "over_refusal_rate": rate(0, answerable),
                      "answer_attempt_coverage": rate(scored, answerable)},
        },
    })
    return folder


def make_retrieval(root, regime):
    save(root / "retrieval" / regime / "aggregate.json", [{
        "method": "bm25", "regime": regime, "unit": "page", "n_evaluated": 480,
        "recall_at_5": 0.5, "recall_at_10": 0.75, "mrr": 0.25,
    }])


def complete_fixture(root):
    for condition in CONDITIONS:
        make_reports(root, condition, "common")
        if condition != "b2":
            make_reports(root, condition, "primary", score=0.6)
    for regime in ("oracle-document", "open-corpus"):
        make_retrieval(root, regime)


def add_judge(folder, *, completed=480, eligible=480):
    manifest = json.loads((folder / "evaluation_manifest.json").read_text())
    save(folder / "judge_report.json", {
        "population": manifest["population"], "pass_threshold": 4,
        "experiments": [{
            "method": manifest["method"], "retrieval_regime": manifest["retrieval_regime"],
            "overall": {
                "counts": {"total_questions": manifest["expected_predictions"],
                           "eligible_judgments": eligible, "completed_judgments": completed},
                "quality": {"mean_score": {"value": 4.0 if completed else None,
                                           "denominator": completed},
                            "pass_rate": rate(completed, completed)},
                "coverage": {"completion_rate": rate(completed, eligible)},
            },
        }],
    })


class BaselineSummaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_complete_reports_keep_primary_and_common_separate(self):
        complete_fixture(self.root)
        summary = build_summary(self.root)
        self.assertTrue(summary["official_complete"])
        self.assertEqual(len(summary["rows"]), 7)
        common = [row for row in summary["rows"] if row["population"] == "common"]
        primary = [row for row in summary["rows"] if row["population"] == "primary"]
        self.assertEqual(len(common), 4)
        self.assertEqual(len(primary), 3)
        self.assertEqual({row["expected"] for row in common}, {480})
        self.assertEqual({row["n_lexical_scored"] for row in common}, {480})
        self.assertEqual({row["expected"] for row in primary}, {595})
        self.assertEqual({row["n_lexical_scored"] for row in primary}, {510})
        self.assertEqual({row["correct_abstention_rate_denominator"] for row in primary}, {85})
        self.assertTrue(all(row["correct_abstention_rate"] is None for row in common))
        self.assertTrue(all(row["judge_status"] == "not_run" for row in summary["rows"]))
        markdown = render_markdown(summary)
        self.assertIn("Common comparison: 480", markdown)
        self.assertIn("Primary evaluation: 595", markdown)
        self.assertIn("Do not compare primary scores with common scores", markdown)

    def test_retrieval_only_attaches_to_b1_common_population(self):
        complete_fixture(self.root)
        for row in build_summary(self.root)["rows"]:
            if row["method"] == "B1" and row["population"] == "common":
                self.assertEqual(row["retrieval_n_evaluated"], 480)
                self.assertEqual(row["retrieval_mrr"], 0.25)
            else:
                self.assertIsNone(row["retrieval_mrr"])
                self.assertIsNone(row["retrieval_n_evaluated"])

    def test_missing_reports_fail_strict_and_do_not_create_fabricated_rows(self):
        make_reports(self.root, "b0", "common")
        with self.assertRaisesRegex(SummaryError, "Incomplete baseline comparison"):
            build_summary(self.root)
        summary = build_summary(self.root, allow_incomplete=True)
        self.assertFalse(summary["official_complete"])
        self.assertEqual(len(summary["rows"]), 1)
        self.assertIn("INCOMPLETE / DEVELOPMENT ONLY", render_markdown(summary))
        self.assertTrue(any("b2/common" in issue for issue in summary["issues"]))

    def test_failed_generations_are_visible_even_when_evaluator_says_ready(self):
        complete_fixture(self.root)
        make_reports(self.root, "b0", "common", failed=4)
        with self.assertRaisesRegex(SummaryError, "generation failures"):
            build_summary(self.root)
        summary = build_summary(self.root, allow_incomplete=True)
        row = next(row for row in summary["rows"] if row["condition"] == "b0" and row["population"] == "common")
        self.assertEqual((row["n_success"], row["n_failed"], row["n_missing"]), (476, 4, 0))
        self.assertEqual(row["status"], "INCOMPLETE")
        self.assertEqual(row["n_lexical_scored"], 476)
        self.assertEqual(row["rouge_l_f1"], 0.5)

    def test_missing_predictions_and_null_scores_are_not_measured_zeros(self):
        make_reports(self.root, "b0", "common", missing=480)
        summary = build_summary(self.root, allow_incomplete=True)
        row = summary["rows"][0]
        self.assertEqual(row["n_missing"], 480)
        self.assertEqual(row["n_lexical_scored"], 0)
        self.assertIsNone(row["rouge_l_f1"])
        self.assertEqual(row["over_refusal_rate"], 0.0)
        write_summary(summary, self.root)
        with (self.root / "summary.csv").open(newline="") as handle:
            saved = next(csv.DictReader(handle))
        self.assertEqual(saved["rouge_l_f1"], "")
        self.assertEqual(saved["over_refusal_rate"], "0.0")

    def test_different_common_question_fingerprints_are_rejected(self):
        complete_fixture(self.root)
        path = self.root / "evaluation/b2/common/evaluation_manifest.json"
        manifest = json.loads(path.read_text())
        manifest["population_question_ids_sha256"] = "c" * 64
        save(path, manifest)
        with self.assertRaisesRegex(SummaryError, "different question IDs"):
            build_summary(self.root, allow_incomplete=True)

    def test_population_mismatch_is_rejected_even_for_development(self):
        folder = make_reports(self.root, "b0", "common")
        path = folder / "lexical_report.json"
        report = json.loads(path.read_text())
        report["population"] = "primary"
        save(path, report)
        with self.assertRaisesRegex(SummaryError, "expected population"):
            build_summary(self.root, allow_incomplete=True)

    def test_count_and_abstention_denominator_mismatches_are_rejected(self):
        folder = make_reports(self.root, "b0", "common")
        path = folder / "abstention_report.json"
        report = json.loads(path.read_text())
        report["primary"]["rates"]["over_refusal_rate"] = rate(0, 595)
        save(path, report)
        with self.assertRaisesRegex(SummaryError, "incorrect gold denominator"):
            build_summary(self.root, allow_incomplete=True)

    def test_judge_scores_use_actual_report_and_missing_judge_is_null(self):
        complete_fixture(self.root)
        add_judge(self.root / "evaluation/b2/common")
        summary = build_summary(self.root)
        for row in summary["rows"]:
            if row["condition"] == "b2":
                self.assertEqual(row["judge_mean_score"], 4.0)
                self.assertEqual(row["judge_pass_rate"], 1.0)
                self.assertEqual(row["judge_pass_denominator"], 480)
                self.assertEqual(row["judge_status"], "complete")
            else:
                self.assertIsNone(row["judge_mean_score"])
                self.assertEqual(row["judge_status"], "not_run")

    def test_failed_judgments_remain_visible_and_block_official_summary(self):
        complete_fixture(self.root)
        add_judge(self.root / "evaluation/b2/common", completed=470)
        with self.assertRaisesRegex(SummaryError, "judge incomplete"):
            build_summary(self.root)
        summary = build_summary(self.root, allow_incomplete=True)
        row = next(row for row in summary["rows"] if row["condition"] == "b2")
        self.assertEqual(row["judge_status"], "incomplete")
        self.assertEqual(row["judge_pass_denominator"], 470)
        self.assertEqual(row["judge_completion_rate"], 470 / 480)

    def test_missing_retrieval_scores_stay_null_and_block_official_summary(self):
        complete_fixture(self.root)
        path = self.root / "retrieval/open-corpus/aggregate.json"
        report = json.loads(path.read_text())
        report[0]["mrr"] = None
        save(path, report)
        with self.assertRaisesRegex(SummaryError, "missing retrieval_mrr"):
            build_summary(self.root)
        summary = build_summary(self.root, allow_incomplete=True)
        row = next(row for row in summary["rows"] if row["condition"] == "b1_open" and row["population"] == "common")
        self.assertIsNone(row["retrieval_mrr"])
        self.assertEqual(row["retrieval_recall_at_5"], 0.5)
        self.assertEqual(row["status"], "INCOMPLETE")

    def test_manifest_and_lexical_count_disagreement_is_rejected(self):
        folder = make_reports(self.root, "b0", "common")
        path = folder / "evaluation_manifest.json"
        manifest = json.loads(path.read_text())
        manifest["successful_generations"] = 479
        save(path, manifest)
        with self.assertRaisesRegex(SummaryError, "manifest and lexical counts differ"):
            build_summary(self.root, allow_incomplete=True)

    def test_missing_enabled_judge_report_is_not_silently_optional(self):
        complete_fixture(self.root)
        path = self.root / "evaluation/b2/common/evaluation_manifest.json"
        manifest = json.loads(path.read_text())
        manifest["judge_enabled"] = True
        save(path, manifest)
        with self.assertRaisesRegex(SummaryError, "judge enabled but judge_report.json missing"):
            build_summary(self.root)

    def test_zero_retrieval_result_is_preserved(self):
        complete_fixture(self.root)
        path = self.root / "retrieval/open-corpus/aggregate.json"
        report = json.loads(path.read_text())
        report[0]["mrr"] = 0.0
        save(path, report)
        summary = build_summary(self.root)
        row = next(row for row in summary["rows"] if row["condition"] == "b1_open" and row["population"] == "common")
        self.assertEqual(row["retrieval_mrr"], 0.0)
        self.assertEqual(row["status"], "COMPLETE")

    def test_cli_writes_three_formats_from_actual_reports(self):
        complete_fixture(self.root)
        self.assertEqual(main(["--run-dir", str(self.root)]), 0)
        for name in ("summary.json", "summary.md", "summary.csv"):
            self.assertTrue((self.root / name).is_file())
        saved = json.loads((self.root / "summary.json").read_text())
        self.assertTrue(saved["official_complete"])
        self.assertEqual(len(saved["source_reports"]), 23)


if __name__ == "__main__":
    unittest.main()
