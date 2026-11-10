"""Offline contract tests; no model, tokenizer download, or synthetic experiment."""
import contextlib
import types
import unittest
from unittest.mock import Mock, patch

from baseline_model import (
    ContextBudgetError,
    GenerationError,
    QwenGenerator,
    build_messages,
    pack_context,
)
from corpus import Unit

SHA = "a" * 40


class FakeTensor(list):
    @property
    def shape(self):
        return (len(self), len(self[0]))


class FakeBatch(dict):
    def to(self, device):
        self.moved_to = device
        return self


class FakeTokenizer:
    pad_token_id = 0
    init_kwargs = {"_commit_hash": SHA}

    def __init__(self):
        self.template_calls = []
        self.call_options = None

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [ord(char) for char in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if i != 0)

    def apply_chat_template(self, messages, **kwargs):
        self.template_calls.append(kwargs)
        return "".join(f"<{message['role']}>{message['content']}" for message in messages) + "<assistant>"

    def __call__(self, texts, **kwargs):
        self.call_options = kwargs
        return FakeBatch(input_ids=FakeTensor([self.encode(texts[0])]))


class FakeModel:
    device = "cuda:0"
    config = types.SimpleNamespace(_commit_hash=SHA, max_position_embeddings=32768)
    generation_config = types.SimpleNamespace(eos_token_id=0)

    def __init__(self, output=None):
        self.output = [ord("O"), ord("K"), 0] if output is None else output
        self.kwargs = None

    def eval(self):
        return self

    def generate(self, input_ids, **kwargs):
        self.kwargs = kwargs
        return [input_ids[0] + self.output]


def fake_torch(available=True):
    return types.SimpleNamespace(
        bfloat16="FAKE_BFLOAT16", float16="FAKE_FLOAT16", float32="FAKE_FLOAT32",
        manual_seed=Mock(), inference_mode=contextlib.nullcontext,
        version=types.SimpleNamespace(cuda="test-only"),
        cuda=types.SimpleNamespace(
            is_available=Mock(return_value=available),
            is_bf16_supported=Mock(return_value=True),
            manual_seed_all=Mock(), synchronize=Mock(),
            get_device_name=Mock(return_value="Test fake GPU"),
        ),
    )


def generator(**kwargs):
    result = QwenGenerator("Qwen/Qwen3-8B", SHA, **kwargs)
    result._tokenizer = FakeTokenizer()
    return result


class TestModelContract(unittest.TestCase):
    def test_constructor_does_not_import_optional_dependencies(self):
        with patch("baseline_model.importlib.import_module", side_effect=AssertionError("unexpected import")):
            QwenGenerator("Qwen/Qwen3-8B", SHA)

    def test_requires_pinned_commit(self):
        for revision in ("main", "123", "z" * 40, None):
            with self.subTest(revision=revision), self.assertRaises(ValueError):
                QwenGenerator("Qwen/Qwen3-8B", revision)

    def test_rejects_invalid_budgets_device_and_cpu_dtype(self):
        for options in ({"max_input_tokens": 0}, {"max_new_tokens": -1}, {"device": "auto"}, {"device": "cpu"}, {"seed": -1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                QwenGenerator("Qwen/Qwen3-8B", SHA, **options)
        QwenGenerator("Qwen/Qwen3-8B", SHA, device="cpu", dtype="float32")

    def test_tokenizer_is_pinned_and_loaded_once(self):
        tokenizer_factory = Mock(return_value=FakeTokenizer())
        module = types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=tokenizer_factory))
        qwen = QwenGenerator("Qwen/Qwen3-8B", SHA, local_files_only=True)
        with patch("baseline_model.importlib.import_module", return_value=module):
            self.assertEqual(qwen.count_tokens("hi"), 2)
            self.assertEqual(qwen.count_tokens("hello"), 5)
        tokenizer_factory.assert_called_once_with("Qwen/Qwen3-8B", revision=SHA, local_files_only=True, trust_remote_code=False)

    def test_message_count_and_generate_use_same_template(self):
        qwen = generator()
        qwen._model = FakeModel()
        qwen._torch = fake_torch()
        messages = build_messages("How?", "Example manual")
        before = qwen.count_messages(messages)
        result = qwen.generate(messages)
        self.assertEqual(result["input_tokens"], before)
        self.assertEqual(result["text"], "OK")
        self.assertEqual(result["output_tokens"], 3)
        self.assertEqual(result["finish_reason"], "stop")
        self.assertGreaterEqual(result["generation_latency_seconds"], 0)
        self.assertFalse(qwen._model.kwargs["do_sample"])
        self.assertEqual(qwen._model.kwargs["num_beams"], 1)
        self.assertFalse(qwen._tokenizer.call_options["add_special_tokens"])
        self.assertFalse(qwen._tokenizer.call_options["truncation"])
        for call in qwen._tokenizer.template_calls:
            self.assertFalse(call["enable_thinking"])

    def test_length_finish_reason_is_exposed(self):
        qwen = generator(max_new_tokens=2)
        qwen._model = FakeModel(output=[65, 66])
        qwen._torch = fake_torch()
        result = qwen.generate(build_messages("How?", "Example"))
        self.assertEqual(result["finish_reason"], "length")

    def test_input_overflow_rejected_before_model_loading(self):
        qwen = generator(max_input_tokens=10)
        qwen._load_model = Mock(side_effect=AssertionError("must not load"))
        with self.assertRaises(ContextBudgetError):
            qwen.generate(build_messages("How?", "Example"))
        qwen._load_model.assert_not_called()

    def test_cuda_unavailable_never_falls_back(self):
        qwen = generator()
        with patch("baseline_model.importlib.import_module", return_value=fake_torch(False)):
            with self.assertRaisesRegex(GenerationError, "no CPU fallback"):
                qwen._load_model()
        self.assertIsNone(qwen._model)

    def test_single_gpu_placement_is_explicit_and_pinned(self):
        qwen = generator()
        factory = Mock(return_value=FakeModel())
        qwen._transformers = types.SimpleNamespace(AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=factory))
        with patch("baseline_model.importlib.import_module", return_value=fake_torch()):
            qwen._load_model()
            qwen._load_model()
        self.assertEqual(factory.call_count, 1)
        options = factory.call_args.kwargs
        self.assertEqual(options["device_map"], {"": "cuda:0"})
        self.assertEqual(options["revision"], SHA)
        self.assertEqual(options["torch_dtype"], "FAKE_BFLOAT16")
        self.assertEqual(options["attn_implementation"], "sdpa")

    def test_truncate_preserves_exact_unicode_prefix(self):
        qwen = generator()
        text = "设备 🔧\ntext"
        self.assertEqual(qwen.truncate_text(text, 4), text[:4])
        self.assertEqual(qwen.truncate_text(text, 0), "")
        self.assertEqual(qwen.truncate_text(text, 999), text)

    def test_prompt_preserves_device_identity_and_b0_can_use_knowledge(self):
        b0 = build_messages("How?", "Device A")
        grounded = build_messages("How?", "Device A", "evidence", "grounded")
        self.assertIn("Device A", b0[1]["content"])
        self.assertIn("Device A", grounded[1]["content"])
        self.assertIn("existing knowledge", b0[0]["content"])
        self.assertIn("Use only", grounded[0]["content"])
        with self.assertRaises(ValueError):
            build_messages("How?", "Device A", "unexpected evidence")


class TestContextPacking(unittest.TestCase):
    def setUp(self):
        self.generator = generator(max_input_tokens=10000)
        self.units = [Unit("a:p1", "a", 1, "A" * 20), Unit("b:p2", "b", 2, "B" * 300)]

    def test_preserves_rank_provenance_and_exact_source(self):
        messages, info = pack_context(self.generator, "How?", "A", self.units, max_context_tokens=1000)
        self.assertEqual([x["unit_id"] for x in info["selected_units"]], ["a:p1", "b:p2"])
        self.assertEqual(info["selected_units"][1]["used_text"], self.units[1].text)
        self.assertEqual(info["context_tokens"], self.generator.count_tokens(info["context_text"]))
        self.assertEqual(info["input_tokens"], self.generator.count_messages(messages))
        self.assertFalse(info["context_truncated"])
        self.assertIn("manual=b; PDF page=2", info["context_text"])

    def test_bm25_truncates_only_final_unit_to_fit_exact_budget(self):
        _, info = pack_context(self.generator, "How?", "A", self.units, max_context_tokens=160)
        self.assertTrue(info["context_truncated"])
        self.assertLessEqual(info["context_tokens"], 160)
        self.assertEqual(info["selected_units"][0]["used_text"], self.units[0].text)
        self.assertFalse(info["selected_units"][0]["truncated"])
        self.assertTrue(info["selected_units"][1]["truncated"])
        self.assertTrue(self.units[1].text.startswith(info["selected_units"][1]["used_text"]))

    def test_total_chat_budget_is_enforced_separately(self):
        empty_length = self.generator.count_messages(build_messages("How?", "A", "", "grounded"))
        self.generator.max_input_tokens = empty_length + 70
        messages, info = pack_context(self.generator, "How?", "A", self.units, max_context_tokens=5000)
        self.assertLessEqual(self.generator.count_messages(messages), self.generator.max_input_tokens)
        self.assertTrue(info["context_truncated"])

    def test_oracle_budget_overflow_is_an_error_not_truncation(self):
        with self.assertRaisesRegex(ContextBudgetError, "oracle page"):
            pack_context(self.generator, "How?", "A", [self.units[1]], max_context_tokens=100, top_k=1, require_full=True)

    def test_oracle_complete_page_retained_verbatim(self):
        _, info = pack_context(self.generator, "How?", "A", [self.units[0]], max_context_tokens=100, top_k=1, require_full=True)
        self.assertEqual(info["selected_units"][0]["used_text"], self.units[0].text)
        self.assertFalse(info["context_truncated"])

    def test_oracle_empty_or_top_k_discard_rejected(self):
        for units, top_k in (([], 1), (self.units, 1)):
            with self.subTest(units=units), self.assertRaises(ContextBudgetError):
                pack_context(self.generator, "How?", "A", units, top_k=top_k, require_full=True)

    def test_no_room_for_source_text_raises(self):
        with self.assertRaises(ContextBudgetError):
            pack_context(self.generator, "How?", "A", self.units, max_context_tokens=1)

    def test_base_prompt_overflow_raises_even_without_evidence(self):
        self.generator.max_input_tokens = 1
        with self.assertRaises(ContextBudgetError):
            pack_context(self.generator, "How?", "A", [])

    def test_top_k_is_explicit_not_implicit_full_ranking(self):
        _, info = pack_context(self.generator, "How?", "A", self.units, top_k=1, max_context_tokens=1000)
        self.assertEqual(len(info["selected_units"]), 1)
        self.assertEqual(info["candidate_units"], 1)
        self.assertFalse(info["context_truncated"])

    def test_dict_units_supported(self):
        unit = {"unit_id": "a:p1", "doc_id": "a", "page_num": 1, "text": "real text"}
        _, info = pack_context(self.generator, "How?", "A", [unit], max_context_tokens=1000)
        self.assertEqual(info["selected_units"][0]["used_text"], "real text")


if __name__ == "__main__":
    unittest.main()
