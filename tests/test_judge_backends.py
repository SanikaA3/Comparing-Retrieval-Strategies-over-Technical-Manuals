"""Mock-only tests for replaceable answer-judge backends."""

import contextlib
import unittest
from unittest.mock import MagicMock, patch

from evaluation.answer.judge_backends import (
    DEFAULT_MODEL_ID,
    BackendDependencyError,
    BackendInferenceError,
    BackendLoadError,
    JudgeBackend,
    TransformersJudgeBackend,
)
from evaluation.answer.llm_judge import build_judge_messages


class FakeBatch(dict):
    def __init__(self):
        input_ids = MagicMock()
        input_ids.shape = (1, 3)
        super().__init__(input_ids=input_ids, attention_mask="attention")
        self.moved_to = None

    def to(self, device):
        self.moved_to = device
        return self


def make_dependencies(*, decoded="raw judge response"):
    tokenizer = MagicMock()
    tokenizer.apply_chat_template.return_value = "rendered prompt"
    tokenizer.return_value = FakeBatch()
    tokenizer.decode.return_value = decoded

    model = MagicMock()
    model.device = "mock-device"
    model.generate.return_value = [[10, 11, 12, 90, 91]]

    transformers = MagicMock()
    transformers.AutoTokenizer.from_pretrained.return_value = tokenizer
    transformers.AutoModelForCausalLM.from_pretrained.return_value = model

    torch = MagicMock()
    torch.inference_mode.return_value = contextlib.nullcontext()
    return transformers, torch, tokenizer, model


def import_side_effect(transformers, torch):
    def load_module(name):
        return {"transformers": transformers, "torch": torch}[name]

    return load_module


class BackendInterfaceTests(unittest.TestCase):
    def test_mock_backend_can_satisfy_protocol(self):
        class MockBackend:
            def generate(self, messages):
                return "raw"

        self.assertIsInstance(MockBackend(), JudgeBackend)


class TransformersBackendConfigurationTests(unittest.TestCase):
    def test_construction_is_lazy_and_does_not_import_dependencies(self):
        with patch(
            "evaluation.answer.judge_backends.importlib.import_module"
        ) as import_module:
            backend = TransformersJudgeBackend(revision="exact-commit")
        import_module.assert_not_called()
        self.assertFalse(backend.is_loaded)

    def test_rejects_invalid_configuration(self):
        for arguments, error in (
            ({"model_id": ""}, TypeError),
            ({"revision": ""}, TypeError),
            ({"tokenizer_revision": ""}, TypeError),
            ({"max_new_tokens": 0}, ValueError),
            ({"max_new_tokens": True}, ValueError),
        ):
            with self.subTest(arguments=arguments):
                with self.assertRaises(error):
                    TransformersJudgeBackend(**arguments)

    def test_exact_model_and_tokenizer_revisions_are_propagated(self):
        transformers, torch, _, model = make_dependencies()
        backend = TransformersJudgeBackend(
            revision="model-commit",
            tokenizer_revision="tokenizer-commit",
            model_kwargs={"torch_dtype": "auto"},
            tokenizer_kwargs={"use_fast": True},
        )
        with patch(
            "evaluation.answer.judge_backends.importlib.import_module",
            side_effect=import_side_effect(transformers, torch),
        ):
            backend.load()

        transformers.AutoTokenizer.from_pretrained.assert_called_once_with(
            DEFAULT_MODEL_ID,
            use_fast=True,
            revision="tokenizer-commit",
        )
        transformers.AutoModelForCausalLM.from_pretrained.assert_called_once_with(
            DEFAULT_MODEL_ID,
            torch_dtype="auto",
            revision="model-commit",
        )
        model.eval.assert_called_once_with()
        self.assertTrue(backend.is_loaded)

    def test_model_revision_is_default_tokenizer_revision(self):
        transformers, torch, _, _ = make_dependencies()
        backend = TransformersJudgeBackend(revision="same-commit")
        with patch(
            "evaluation.answer.judge_backends.importlib.import_module",
            side_effect=import_side_effect(transformers, torch),
        ):
            backend.load()
        transformers.AutoTokenizer.from_pretrained.assert_called_once_with(
            DEFAULT_MODEL_ID,
            revision="same-commit",
        )

    def test_load_is_idempotent(self):
        transformers, torch, _, _ = make_dependencies()
        backend = TransformersJudgeBackend()
        with patch(
            "evaluation.answer.judge_backends.importlib.import_module",
            side_effect=import_side_effect(transformers, torch),
        ) as import_module:
            backend.load()
            backend.load()
        self.assertEqual(import_module.call_count, 2)
        transformers.AutoTokenizer.from_pretrained.assert_called_once()
        transformers.AutoModelForCausalLM.from_pretrained.assert_called_once()


class TransformersBackendInferenceTests(unittest.TestCase):
    def run_backend(self, *, max_new_tokens=73):
        transformers, torch, tokenizer, model = make_dependencies()
        backend = TransformersJudgeBackend(max_new_tokens=max_new_tokens)
        messages = build_judge_messages("question", "reference", "answer")
        with patch(
            "evaluation.answer.judge_backends.importlib.import_module",
            side_effect=import_side_effect(transformers, torch),
        ):
            response = backend.generate(messages)
        return response, messages, tokenizer, model, torch

    def test_uses_qwen_chat_template_with_thinking_disabled(self):
        _, messages, tokenizer, _, _ = self.run_backend()
        tokenizer.apply_chat_template.assert_called_once_with(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def test_uses_greedy_decoding_and_configured_token_limit(self):
        _, _, tokenizer, model, torch = self.run_backend(max_new_tokens=91)
        batch = tokenizer.return_value
        self.assertEqual(batch.moved_to, "mock-device")
        model.generate.assert_called_once_with(
            input_ids=batch["input_ids"],
            attention_mask="attention",
            max_new_tokens=91,
            do_sample=False,
            num_beams=1,
        )
        torch.inference_mode.assert_called_once_with()

    def test_decodes_only_tokens_after_input_prefix(self):
        response, _, tokenizer, _, _ = self.run_backend()
        tokenizer.decode.assert_called_once_with([90, 91], skip_special_tokens=True)
        self.assertEqual(response, "raw judge response")

    def test_returns_raw_text_without_stage_one_parsing(self):
        transformers, torch, tokenizer, _ = make_dependencies(decoded="not JSON")
        backend = TransformersJudgeBackend()
        with patch(
            "evaluation.answer.judge_backends.importlib.import_module",
            side_effect=import_side_effect(transformers, torch),
        ):
            self.assertEqual(
                backend.generate([{"role": "user", "content": "prompt"}]),
                "not JSON",
            )
        tokenizer.decode.assert_called_once()


class TransformersBackendErrorTests(unittest.TestCase):
    def test_missing_optional_dependency_is_clear_and_lazy(self):
        backend = TransformersJudgeBackend()
        with patch(
            "evaluation.answer.judge_backends.importlib.import_module",
            side_effect=ImportError("missing"),
        ):
            with self.assertRaisesRegex(
                BackendDependencyError,
                "requires the optional 'transformers' and 'torch' packages",
            ):
                backend.load()

    def test_model_loading_failure_is_distinct(self):
        transformers, torch, _, _ = make_dependencies()
        transformers.AutoModelForCausalLM.from_pretrained.side_effect = OSError(
            "unavailable"
        )
        backend = TransformersJudgeBackend()
        with patch(
            "evaluation.answer.judge_backends.importlib.import_module",
            side_effect=import_side_effect(transformers, torch),
        ):
            with self.assertRaisesRegex(BackendLoadError, "failed to load"):
                backend.load()

    def test_inference_failure_is_distinct(self):
        transformers, torch, tokenizer, _ = make_dependencies()
        tokenizer.apply_chat_template.side_effect = RuntimeError("template failure")
        backend = TransformersJudgeBackend()
        with patch(
            "evaluation.answer.judge_backends.importlib.import_module",
            side_effect=import_side_effect(transformers, torch),
        ):
            with self.assertRaisesRegex(BackendInferenceError, "inference failed"):
                backend.generate([{"role": "user", "content": "prompt"}])

    def test_message_validation_errors_are_not_inference_errors(self):
        backend = TransformersJudgeBackend()
        invalid_cases = (
            ([], ValueError),
            ("prompt", TypeError),
            ([{"role": "tool", "content": "x"}], ValueError),
            ([{"role": "user", "content": None}], TypeError),
            ([{"role": "user", "content": "x", "extra": True}], ValueError),
        )
        for messages, error in invalid_cases:
            with self.subTest(messages=messages):
                with self.assertRaises(error):
                    backend.generate(messages)
