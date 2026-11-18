"""Task-3 population boundaries and explicit judge runtime regression tests."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from evaluation.answer.cli import (
    IncompleteEvaluationError,
    JudgeConfigurationError,
    build_parser,
    run_evaluate,
    run_smoke_judge,
)
from evaluation.answer.evaluate_answers import load_answer_questions
from evaluation.answer.judge_backends import (
    BackendInferenceError,
    BackendLoadError,
    TransformersJudgeBackend,
)
from evaluation.answer.prediction_io import PredictionFileError
from evaluation.answer.run_llm_judge import JudgeRunConfig, judge_cache_key


REVISION = "a" * 40
FIXTURE = Path(__file__).resolve().parents[1] / "evaluation/answer/judge_calibration_cases.jsonl"


def valid_judgment():
    return json.dumps({
        "score": 5,
        "label": "fully_correct",
        "error_types": [],
        "has_unsupported_claim": False,
        "rationale": "Synthetic test judgment.",
    })


class RecordingBackend:
    instances = []

    def __init__(self, **kwargs):
        self.configuration = kwargs
        self.loaded = False
        self.__class__.instances.append(self)

    def load(self):
        self.loaded = True

    def generate(self, messages):
        return valid_judgment()


class PopulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions = load_answer_questions()
        cls.common = [q for q in cls.questions if q["scoring"] == "full" and q["answerable"]]

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input_path = self.root / "predictions.jsonl"

    def write_predictions(self, questions, *, ignored_failed=False):
        rows = []
        for q in questions:
            failed = ignored_failed and not (q["scoring"] == "full" and q["answerable"])
            rows.append({
                "question_id": q["question_id"],
                "method": "B2",
                "retrieval_regime": "oracle-context",
                "generated_answer": "" if failed else q["gt_answer_snippet"],
                "generation_status": "failed" if failed else "success",
            })
        self.input_path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def evaluate(self, population="primary", **kwargs):
        return run_evaluate(
            predictions_path=self.input_path,
            output_dir=self.root / population,
            population=population,
            **kwargs,
        )

    def test_b2_common_subset_is_formal_without_fake_extra_rows(self):
        self.write_predictions(self.common)
        output = self.evaluate("full-answerable")
        manifest = output["manifest"]
        self.assertEqual(len(output["results"]), 480)
        self.assertEqual(manifest["expected_predictions"], 480)
        self.assertEqual(manifest["submitted_predictions"], 480)
        self.assertEqual(manifest["population_answerable"], 480)
        self.assertEqual(manifest["population_unanswerable"], 0)
        self.assertEqual(manifest["ignored_predictions"], 0)
        self.assertTrue(manifest["official_report_ready"])
        self.assertEqual(output["lexical_report"]["population"], "full-answerable")
        expected_hash = hashlib.sha256(
            "\n".join(sorted(q["question_id"] for q in self.common)).encode()
        ).hexdigest()
        self.assertEqual(manifest["population_question_ids_sha256"], expected_hash)

    def test_primary_file_can_be_scored_on_common_subset_and_counts_exclude_ignored(self):
        self.write_predictions(self.questions, ignored_failed=True)
        output = self.evaluate("full-answerable")
        manifest = output["manifest"]
        self.assertEqual(manifest["source_predictions"], 595)
        self.assertEqual(manifest["ignored_predictions"], 115)
        self.assertEqual(manifest["submitted_predictions"], 480)
        self.assertEqual(manifest["successful_generations"], 480)
        self.assertEqual(manifest["failed_generations"], 0)
        self.assertTrue(manifest["official_report_ready"])
        self.assertTrue(all(r["scoring"] == "full" and r["answerable"] for r in output["results"]))

    def test_full_population_keeps_80_unanswerable_questions(self):
        self.write_predictions(self.questions)
        output = self.evaluate("full")
        manifest = output["manifest"]
        self.assertEqual(manifest["expected_predictions"], 560)
        self.assertEqual(manifest["population_answerable"], 480)
        self.assertEqual(manifest["population_unanswerable"], 80)
        self.assertEqual(manifest["ignored_predictions"], 35)

    def test_default_primary_population_is_still_595(self):
        self.write_predictions(self.questions)
        output = self.evaluate()
        self.assertEqual(output["manifest"]["expected_predictions"], 595)
        self.assertEqual(output["manifest"]["population_answerable"], 510)
        self.assertEqual(output["manifest"]["population_unanswerable"], 85)

    def test_selected_missing_predictions_are_not_covered_by_extra_rows(self):
        missing_id = self.common[0]["question_id"]
        self.write_predictions([q for q in self.questions if q["question_id"] != missing_id])
        with self.assertRaises(IncompleteEvaluationError):
            self.evaluate("full-answerable")
        output = self.evaluate("full-answerable", allow_incomplete=True)
        self.assertEqual(output["manifest"]["missing_predictions"], 1)
        self.assertEqual(output["manifest"]["submitted_predictions"], 479)
        self.assertFalse(output["manifest"]["official_report_ready"])

    def test_unknown_ids_are_rejected_before_population_filtering(self):
        self.write_predictions(self.questions)
        with self.input_path.open("a") as handle:
            handle.write(json.dumps({
                "question_id": "definitely-not-a-benchmark-id",
                "method": "B2", "retrieval_regime": "oracle-context",
                "generated_answer": "ignored?", "generation_status": "success",
            }) + "\n")
        with self.assertRaises(PredictionFileError):
            self.evaluate("full-answerable")

    def test_runtime_flags_require_judging(self):
        self.write_predictions(self.common)
        with self.assertRaisesRegex(JudgeConfigurationError, "require --judge"):
            self.evaluate("full-answerable", device="cuda")

    def test_evaluate_passes_runtime_options_and_records_them(self):
        self.write_predictions(self.common[:1])
        RecordingBackend.instances = []
        with patch("evaluation.answer.judge_backends.TransformersJudgeBackend", RecordingBackend):
            output = self.evaluate(
                "full-answerable", allow_incomplete=True, judge=True,
                revision=REVISION, device="cuda", dtype="bfloat16",
            )
        backend = RecordingBackend.instances[0]
        self.assertEqual(backend.configuration["model_kwargs"], {
            "device_map": {"": "cuda"}, "torch_dtype": "bfloat16",
        })
        self.assertTrue(backend.loaded)
        configuration = output["manifest"]["judge_configuration"]
        self.assertEqual(configuration["device"], "cuda")
        self.assertEqual(configuration["dtype"], "bfloat16")

    def test_smoke_passes_cpu_runtime_options_and_records_them(self):
        RecordingBackend.instances = []
        with patch("evaluation.answer.judge_backends.TransformersJudgeBackend", RecordingBackend):
            output = run_smoke_judge(
                calibration_path=FIXTURE, output_dir=self.root / "smoke",
                revision=REVISION, device="cpu", dtype="float32",
            )
        self.assertEqual(RecordingBackend.instances[0].configuration["model_kwargs"], {
            "device_map": {"": "cpu"}, "torch_dtype": "float32",
        })
        self.assertEqual(output["manifest"]["device"], "cpu")
        self.assertEqual(output["manifest"]["dtype"], "float32")

    def test_cli_exposes_population_and_runtime_options(self):
        args = build_parser().parse_args([
            "evaluate", "--predictions", "x.jsonl", "--output-dir", "report",
            "--population", "full-answerable", "--judge", "--device", "cuda",
            "--dtype", "bfloat16",
        ])
        self.assertEqual((args.population, args.device, args.dtype), ("full-answerable", "cuda", "bfloat16"))


class JudgeRuntimeTests(unittest.TestCase):
    def fake_runtime(self):
        transformers = MagicMock()
        torch = MagicMock()
        torch.cuda.is_available.return_value = True
        torch.cuda.is_bf16_supported.return_value = True
        return transformers, torch

    def test_cuda_unavailable_errors_before_download_and_never_falls_back(self):
        transformers, torch = self.fake_runtime()
        torch.cuda.is_available.return_value = False
        with patch("evaluation.answer.judge_backends.importlib.import_module", side_effect=lambda name: {"transformers": transformers, "torch": torch}[name]):
            with self.assertRaisesRegex(BackendLoadError, "CPU fallback is disabled"):
                TransformersJudgeBackend(model_kwargs={"device_map": {"": "cuda"}}).load()
        transformers.AutoTokenizer.from_pretrained.assert_not_called()
        transformers.AutoModelForCausalLM.from_pretrained.assert_not_called()

    def test_dtype_resolves_to_torch_type_and_fixed_device_map_is_preserved(self):
        transformers, torch = self.fake_runtime()
        with patch("evaluation.answer.judge_backends.importlib.import_module", side_effect=lambda name: {"transformers": transformers, "torch": torch}[name]):
            backend = TransformersJudgeBackend(model_kwargs={
                "device_map": {"": "cuda"}, "torch_dtype": "bfloat16",
            })
            backend.load()
        options = transformers.AutoModelForCausalLM.from_pretrained.call_args.kwargs
        self.assertIs(options["torch_dtype"], torch.bfloat16)
        self.assertEqual(options["device_map"], {"": "cuda"})

    def test_bfloat16_unsupported_cuda_is_actionable(self):
        transformers, torch = self.fake_runtime()
        torch.cuda.is_bf16_supported.return_value = False
        with patch("evaluation.answer.judge_backends.importlib.import_module", side_effect=lambda name: {"transformers": transformers, "torch": torch}[name]):
            with self.assertRaisesRegex(BackendLoadError, "choose --dtype float16"):
                TransformersJudgeBackend(model_kwargs={
                    "device_map": {"": "cuda"}, "torch_dtype": "bfloat16",
                }).load()
        transformers.AutoTokenizer.from_pretrained.assert_not_called()

    def test_context_overflow_rejects_without_silent_truncation(self):
        backend = TransformersJudgeBackend(max_new_tokens=32)
        backend._model = MagicMock()
        backend._model.config.max_position_embeddings = 100
        backend._tokenizer = MagicMock()
        backend._tokenizer.model_max_length = 100
        backend._tokenizer.return_value = {"input_ids": SimpleNamespace(shape=(1, 80))}
        backend._torch = MagicMock()
        with self.assertRaisesRegex(BackendInferenceError, "not silently truncated"):
            backend.generate([{"role": "user", "content": "long prompt"}])
        backend._model.generate.assert_not_called()

    def test_explicit_runtime_changes_judge_cache_identity(self):
        record = {
            "question_id": "q", "question_text": "question",
            "reference_answer": "reference", "generated_answer": "answer",
            "answerable": True, "generation_status": "success",
            "method": "B0", "retrieval_regime": "none",
        }
        base = JudgeRunConfig(model_id="model", revision=REVISION)
        cpu = JudgeRunConfig(model_id="model", revision=REVISION, device="cpu", dtype="float32")
        cuda = JudgeRunConfig(model_id="model", revision=REVISION, device="cuda", dtype="bfloat16")
        self.assertNotIn("device", base.cache_configuration())
        self.assertNotIn("dtype", base.cache_configuration())
        self.assertEqual(len({judge_cache_key(record, config) for config in (base, cpu, cuda)}), 3)


if __name__ == "__main__":
    unittest.main()
