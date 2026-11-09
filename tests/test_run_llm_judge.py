"""Tests for resumable answer-judge execution and JSONL caching."""

import json
import tempfile
import unittest
import warnings
from copy import deepcopy
from pathlib import Path

from evaluation.answer.abstention import evaluate_abstentions
from evaluation.answer.evaluate_answers import evaluate_predictions
from evaluation.answer.run_llm_judge import (
    CHECKPOINT_VERSION,
    CheckpointError,
    CheckpointWarning,
    JudgeRunConfig,
    judge_cache_key,
    load_completed_judgments,
    run_judge_batch,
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


def make_prediction(question_id="manual_Q001", **overrides):
    prediction = {
        "question_id": question_id,
        "generated_answer": "120 volts",
        "generation_success": True,
        "method": "B1",
        "retrieval_regime": "open-corpus",
        "metadata": {"retrieved_page": 7},
    }
    prediction.update(overrides)
    return prediction


def judge_response(score=5, label="fully_correct"):
    return json.dumps(
        {
            "score": score,
            "label": label,
            "error_types": [],
            "has_unsupported_claim": False,
            "rationale": "Mock judgment.",
        }
    )


def normalized_results(questions=None, predictions=None, *, abstentions=True):
    questions = questions or [make_question()]
    predictions = predictions or [make_prediction()]
    results = evaluate_predictions(predictions, questions=questions)
    return evaluate_abstentions(results) if abstentions else results


class FakeBackend:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def generate(self, messages):
        self.calls.append(messages)
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return output


class JudgeRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.checkpoint = Path(self.temporary_directory.name) / "judge.jsonl"
        self.config = JudgeRunConfig(
            model_id="Qwen/Qwen3-8B",
            revision="exact-model-commit",
        )

    def test_first_run_evaluates_all_eligible_rows_and_checkpoints_each(self):
        questions = [make_question("manual_Q001"), make_question("manual_Q002")]
        predictions = [
            make_prediction("manual_Q001"),
            make_prediction("manual_Q002", generated_answer="240 volts"),
        ]
        results = normalized_results(questions, predictions)
        backend = FakeBackend([judge_response(), judge_response(1, "incorrect")])
        enriched = run_judge_batch(
            results,
            backend=backend,
            config=self.config,
            checkpoint_path=self.checkpoint,
        )
        self.assertEqual(len(backend.calls), 2)
        self.assertEqual(
            [result["judge_evaluation"]["status"] for result in enriched],
            ["complete", "complete"],
        )
        rows = [json.loads(line) for line in self.checkpoint.read_text().splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["checkpoint_version"] == CHECKPOINT_VERSION for row in rows))
        self.assertTrue(all("raw_response" in row["judge_evaluation"] for row in rows))

    def test_resume_skips_previously_completed_judgments(self):
        results = normalized_results()
        first_backend = FakeBackend([judge_response()])
        first = run_judge_batch(
            results,
            backend=first_backend,
            config=self.config,
            checkpoint_path=self.checkpoint,
        )
        second_backend = FakeBackend([])
        second = run_judge_batch(
            results,
            backend=second_backend,
            config=self.config,
            checkpoint_path=self.checkpoint,
        )
        self.assertEqual(second_backend.calls, [])
        self.assertEqual(second[0]["judge_evaluation"], first[0]["judge_evaluation"])
        self.assertEqual(len(self.checkpoint.read_text().splitlines()), 1)

    def test_failed_and_invalid_attempts_are_retried(self):
        results = normalized_results()
        for first_output, expected_status in (
            (RuntimeError("device failure"), "inference_error"),
            ("not JSON", "invalid_json"),
        ):
            with self.subTest(expected_status=expected_status):
                checkpoint = self.checkpoint.with_name(expected_status + ".jsonl")
                first = run_judge_batch(
                    results,
                    backend=FakeBackend([first_output]),
                    config=self.config,
                    checkpoint_path=checkpoint,
                )
                self.assertEqual(first[0]["judge_evaluation"]["status"], expected_status)
                retry_backend = FakeBackend([judge_response()])
                retry = run_judge_batch(
                    results,
                    backend=retry_backend,
                    config=self.config,
                    checkpoint_path=checkpoint,
                )
                self.assertEqual(len(retry_backend.calls), 1)
                self.assertEqual(retry[0]["judge_evaluation"]["status"], "complete")
                self.assertEqual(len(checkpoint.read_text().splitlines()), 2)

    def test_answer_question_and_reference_changes_invalidate_cache(self):
        original = normalized_results()
        run_judge_batch(
            original,
            backend=FakeBackend([judge_response()]),
            config=self.config,
            checkpoint_path=self.checkpoint,
        )
        variants = [
            normalized_results(predictions=[make_prediction(generated_answer="240 volts")]),
            normalized_results(
                questions=[make_question(question_text="Which voltage is required?")]
            ),
            normalized_results(
                questions=[make_question(gt_answer_snippet="Use 120 V only.")]
            ),
        ]
        original_key = judge_cache_key(original[0], self.config)
        for variant in variants:
            with self.subTest(record=variant[0]):
                self.assertNotEqual(judge_cache_key(variant[0], self.config), original_key)
                backend = FakeBackend([judge_response()])
                run_judge_batch(
                    variant,
                    backend=backend,
                    config=self.config,
                    checkpoint_path=self.checkpoint,
                )
                self.assertEqual(len(backend.calls), 1)

    def test_configuration_changes_invalidate_cache(self):
        result = normalized_results()[0]
        variants = (
            JudgeRunConfig("Qwen/Qwen3-8B", "different-commit"),
            JudgeRunConfig("Qwen/Qwen3-8B", "exact-model-commit", max_new_tokens=512),
            JudgeRunConfig(
                "Qwen/Qwen3-8B",
                "exact-model-commit",
                quantization="bnb-4bit",
            ),
        )
        original_key = judge_cache_key(result, self.config)
        for config in variants:
            with self.subTest(config=config):
                self.assertNotEqual(judge_cache_key(result, config), original_key)

    def test_backend_configuration_must_match_cache_configuration(self):
        backend = FakeBackend([judge_response()])
        backend.model_id = "Qwen/Qwen3-8B"
        backend.revision = "different-runtime-commit"
        backend.tokenizer_revision = "exact-model-commit"
        backend.max_new_tokens = 256
        with self.assertRaisesRegex(ValueError, "backend revision"):
            run_judge_batch(
                normalized_results(),
                backend=backend,
                config=self.config,
                checkpoint_path=self.checkpoint,
            )
        self.assertEqual(backend.calls, [])
        self.assertFalse(self.checkpoint.exists())

    def test_cache_fingerprint_must_match_current_configuration(self):
        results = normalized_results()
        run_judge_batch(
            results,
            backend=FakeBackend([judge_response()]),
            config=self.config,
            checkpoint_path=self.checkpoint,
        )
        row = json.loads(self.checkpoint.read_text().strip())
        row["config_fingerprint"] = "0" * 64
        self.checkpoint.write_text(json.dumps(row) + "\n", encoding="utf-8")

        backend = FakeBackend([judge_response()])
        run_judge_batch(
            results,
            backend=backend,
            config=self.config,
            checkpoint_path=self.checkpoint,
        )
        self.assertEqual(len(backend.calls), 1)

    def test_methods_and_regimes_do_not_share_keys(self):
        base = normalized_results()[0]
        method_variant = normalized_results(
            predictions=[make_prediction(method="M1")]
        )[0]
        regime_variant = normalized_results(
            predictions=[make_prediction(retrieval_regime="oracle-document")]
        )[0]
        keys = {
            judge_cache_key(result, self.config)
            for result in (base, method_variant, regime_variant)
        }
        self.assertEqual(len(keys), 3)

    def test_skipped_states_are_classified_without_checkpoint_or_backend_calls(self):
        questions = [
            make_question("q-unanswerable", answerable=False, gt_answer_snippet="Not Answered"),
            make_question("q-missing"),
            make_question("q-failed"),
            make_question("q-empty"),
        ]
        predictions = [
            make_prediction("q-unanswerable"),
            make_prediction("q-failed", generation_success=False, generated_answer=""),
            make_prediction("q-empty", generated_answer="  "),
        ]
        results = normalized_results(questions, predictions)
        backend = FakeBackend([])
        enriched = run_judge_batch(
            results,
            backend=backend,
            config=self.config,
            checkpoint_path=self.checkpoint,
        )
        self.assertEqual(
            [result["judge_evaluation"]["status"] for result in enriched],
            [
                "skipped_unanswerable",
                "skipped_missing_prediction",
                "skipped_generation_failure",
                "skipped_empty_response",
            ],
        )
        self.assertEqual(backend.calls, [])
        self.assertFalse(self.checkpoint.exists())

    def test_malformed_rows_warn_and_do_not_hide_reusable_completed_rows(self):
        results = normalized_results()
        run_judge_batch(
            results,
            backend=FakeBackend([judge_response()]),
            config=self.config,
            checkpoint_path=self.checkpoint,
        )
        with self.checkpoint.open("a", encoding="utf-8") as handle:
            handle.write('{"interrupted":')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            backend = FakeBackend([])
            resumed = run_judge_batch(
                results,
                backend=backend,
                config=self.config,
                checkpoint_path=self.checkpoint,
            )
        self.assertEqual(resumed[0]["judge_evaluation"]["status"], "complete")
        self.assertEqual(backend.calls, [])
        self.assertTrue(any(issubclass(item.category, CheckpointWarning) for item in caught))

    def test_interrupted_tail_is_separated_before_retry_append(self):
        self.checkpoint.write_text('{"interrupted":', encoding="utf-8")
        results = normalized_results()
        with self.assertWarns(CheckpointWarning):
            run_judge_batch(
                results,
                backend=FakeBackend([judge_response()]),
                config=self.config,
                checkpoint_path=self.checkpoint,
            )
        lines = self.checkpoint.read_text().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(json.loads(lines[1])["judge_evaluation"]["status"], "complete")
        with self.assertWarns(CheckpointWarning):
            completed = load_completed_judgments(self.checkpoint)
        self.assertEqual(len(completed), 1)

    def test_conflicting_completed_duplicates_raise(self):
        results = normalized_results()
        run_judge_batch(
            results,
            backend=FakeBackend([judge_response()]),
            config=self.config,
            checkpoint_path=self.checkpoint,
        )
        row = json.loads(self.checkpoint.read_text().strip())
        conflicting = deepcopy(row)
        conflicting_raw = judge_response(1, "incorrect")
        conflicting["judge_evaluation"].update(
            {
                "score": 1,
                "label": "incorrect",
                "raw_response": conflicting_raw,
            }
        )
        with self.checkpoint.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(conflicting) + "\n")
        with self.assertRaisesRegex(CheckpointError, "conflicting completed"):
            load_completed_judgments(self.checkpoint)

    def test_incomplete_completed_row_warns_and_is_retried(self):
        results = normalized_results()
        run_judge_batch(
            results,
            backend=FakeBackend([judge_response()]),
            config=self.config,
            checkpoint_path=self.checkpoint,
        )
        row = json.loads(self.checkpoint.read_text().strip())
        del row["judge_evaluation"]["raw_response"]
        self.checkpoint.write_text(json.dumps(row) + "\n", encoding="utf-8")

        backend = FakeBackend([judge_response()])
        with self.assertWarns(CheckpointWarning):
            enriched = run_judge_batch(
                results,
                backend=backend,
                config=self.config,
                checkpoint_path=self.checkpoint,
            )
        self.assertEqual(len(backend.calls), 1)
        self.assertEqual(enriched[0]["judge_evaluation"]["status"], "complete")

    def test_preserves_input_fields_without_mutation(self):
        results = normalized_results()
        original = deepcopy(results)
        enriched = run_judge_batch(
            results,
            backend=FakeBackend([judge_response()]),
            config=self.config,
            checkpoint_path=self.checkpoint,
        )
        self.assertEqual(results, original)
        for field, value in original[0].items():
            self.assertEqual(enriched[0][field], value)
        self.assertIn("lexical_scores", enriched[0])
        self.assertIn("abstention_evaluation", enriched[0])
        self.assertEqual(enriched[0]["metadata"], {"retrieved_page": 7})
