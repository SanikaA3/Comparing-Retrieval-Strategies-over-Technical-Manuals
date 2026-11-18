"""Replaceable inference backends for answer judging."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable


DEFAULT_MODEL_ID = "Qwen/Qwen3-8B"


@runtime_checkable
class JudgeBackend(Protocol):
    """Minimal interface implemented by answer-judge inference backends."""

    def generate(self, messages: Sequence[Mapping[str, str]]) -> str:
        """Generate and return one raw judge response."""


class BackendError(RuntimeError):
    """Base class for judge-backend failures."""


class BackendDependencyError(BackendError):
    """Raised when optional inference dependencies are unavailable."""


class BackendLoadError(BackendError):
    """Raised when the tokenizer or model cannot be loaded."""


class BackendInferenceError(BackendError):
    """Raised when prompt construction, inference, or decoding fails."""


class TransformersJudgeBackend:
    """Lazy Hugging Face Transformers backend for the provisional Qwen3 judge."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        revision: str | None = None,
        tokenizer_revision: str | None = None,
        max_new_tokens: int = 256,
        model_kwargs: Mapping[str, Any] | None = None,
        tokenizer_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        if not isinstance(model_id, str) or not model_id:
            raise TypeError("model_id must be a non-empty string")
        if revision is not None and (
            not isinstance(revision, str) or not revision
        ):
            raise TypeError("revision must be a non-empty string or None")
        if tokenizer_revision is not None and (
            not isinstance(tokenizer_revision, str) or not tokenizer_revision
        ):
            raise TypeError(
                "tokenizer_revision must be a non-empty string or None"
            )
        if type(max_new_tokens) is not int or max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer")

        self.model_id = model_id
        self.revision = revision
        self.tokenizer_revision = (
            tokenizer_revision if tokenizer_revision is not None else revision
        )
        self.max_new_tokens = max_new_tokens
        self.model_kwargs = dict(model_kwargs or {})
        self.tokenizer_kwargs = dict(tokenizer_kwargs or {})

        self._torch = None
        self._tokenizer = None
        self._model = None

    @property
    def is_loaded(self) -> bool:
        """Return whether the model and tokenizer have been loaded."""
        return self._model is not None and self._tokenizer is not None

    def load(self) -> None:
        """Load optional dependencies, tokenizer, and model exactly once."""
        if self.is_loaded:
            return

        try:
            transformers = importlib.import_module("transformers")
            torch = importlib.import_module("torch")
        except ImportError as error:
            raise BackendDependencyError(
                "Qwen3 judging requires the optional 'transformers' and 'torch' "
                "packages; install them before using TransformersJudgeBackend"
            ) from error

        tokenizer_options = dict(self.tokenizer_kwargs)
        if self.tokenizer_revision is not None:
            tokenizer_options["revision"] = self.tokenizer_revision

        model_options = dict(self.model_kwargs)
        if self.revision is not None:
            model_options["revision"] = self.revision

        device_map = model_options.get("device_map")
        requested_devices = (
            list(device_map.values())
            if isinstance(device_map, Mapping)
            else [device_map]
        )
        requests_cuda = any(
            isinstance(device, str) and device.startswith("cuda")
            for device in requested_devices
        )
        if requests_cuda and not torch.cuda.is_available():
            raise BackendLoadError(
                "CUDA was requested but PyTorch cannot access a GPU. Run on an "
                "allocated GPU node with a CUDA-enabled PyTorch install, or "
                "explicitly choose --device cpu; CPU fallback is disabled."
            )
        dtype = model_options.get("torch_dtype")
        if dtype in ("bfloat16", "float16", "float32"):
            if (
                requests_cuda
                and dtype == "bfloat16"
                and not torch.cuda.is_bf16_supported()
            ):
                raise BackendLoadError(
                    "The selected CUDA device does not support bfloat16; "
                    "choose --dtype float16 or float32."
                )
            model_options["torch_dtype"] = getattr(torch, dtype)

        try:
            tokenizer = transformers.AutoTokenizer.from_pretrained(
                self.model_id,
                **tokenizer_options,
            )
            model = transformers.AutoModelForCausalLM.from_pretrained(
                self.model_id,
                **model_options,
            )
            model.eval()
        except Exception as error:
            raise BackendLoadError(
                f"failed to load judge model or tokenizer for {self.model_id!r}: "
                f"{error}. Explicit device placement requires the accelerate "
                "package as well as compatible Transformers and PyTorch."
            ) from error

        self._torch = torch
        self._tokenizer = tokenizer
        self._model = model

    def generate(self, messages: Sequence[Mapping[str, str]]) -> str:
        """Generate raw response text with deterministic non-thinking decoding."""
        normalized_messages = _validate_messages(messages)
        self.load()

        try:
            prompt = self._tokenizer.apply_chat_template(
                normalized_messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            model_inputs = self._tokenizer([prompt], return_tensors="pt")
            if hasattr(model_inputs, "to"):
                model_inputs = model_inputs.to(self._model.device)

            input_length = model_inputs["input_ids"].shape[-1]
            context_limits = [
                getattr(self._model.config, "max_position_embeddings", None),
                getattr(self._tokenizer, "model_max_length", None),
            ]
            context_limits = [
                limit
                for limit in context_limits
                if type(limit) is int and 0 < limit < 100_000_000
            ]
            if context_limits and input_length + self.max_new_tokens > min(context_limits):
                raise BackendInferenceError(
                    f"Judge prompt has {input_length} tokens and reserves "
                    f"{self.max_new_tokens} generated tokens, exceeding the "
                    f"model context limit {min(context_limits)}. Shorten the "
                    "generated answer under a declared policy, reduce "
                    "--max-new-tokens, or use a larger-context judge. The "
                    "question/reference/answer was not silently truncated."
                )
            with self._torch.inference_mode():
                output_ids = self._model.generate(
                    **model_inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                )

            generated_ids = output_ids[0][input_length:]
            return self._tokenizer.decode(
                generated_ids,
                skip_special_tokens=True,
            )
        except BackendInferenceError:
            raise
        except Exception as error:
            raise BackendInferenceError(
                f"judge inference failed for {self.model_id!r}: {error}"
            ) from error


def _validate_messages(
    messages: Sequence[Mapping[str, str]],
) -> list[dict[str, str]]:
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
        raise TypeError("messages must be a sequence of mappings")
    if not messages:
        raise ValueError("messages must not be empty")

    normalized = []
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise TypeError(f"message {index} must be a mapping")
        if set(message) != {"role", "content"}:
            raise ValueError(
                f"message {index} must contain exactly role and content"
            )
        role = message["role"]
        content = message["content"]
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"message {index} has an unsupported role")
        if not isinstance(content, str):
            raise TypeError(f"message {index} content must be a string")
        normalized.append({"role": role, "content": content})
    return normalized
