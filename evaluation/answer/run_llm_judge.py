"""Resumable JSONL execution for answer-judge evaluation."""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from evaluation.answer.llm_judge import (
    PROMPT_VERSION,
    SCHEMA_VERSION,
    build_judge_messages,
    evaluate_judgments,
    parse_judge_response,
)


CHECKPOINT_VERSION = "llm-judge-checkpoint-v1"
DEFAULT_INPUT_MODE = "question-reference-generated-answer-v1"
_CACHE_RECORD_FIELDS = frozenset(
    {
        "question_id",
        "question_text",
        "reference_answer",
        "generated_answer",
        "answerable",
        "generation_status",
        "method",
        "retrieval_regime",
    }
)
_PROMPT_HASH_INPUTS = (
    "<QUESTION_TEXT>",
    "<REFERENCE_ANSWER>",
    "<GENERATED_ANSWER>",
)


class CheckpointError(ValueError):
    """Raised when checkpoint contents are internally inconsistent."""


class CheckpointWarning(UserWarning):
    """Warns that a malformed checkpoint row was ignored and will be retried."""


@dataclass(frozen=True)
class JudgeRunConfig:
    """Configuration fields that define judge-cache compatibility."""

    model_id: str
    revision: str
    tokenizer_revision: str | None = None
    max_new_tokens: int = 256
    enable_thinking: bool = False
    do_sample: bool = False
    num_beams: int = 1
    quantization: str | None = None
    input_mode: str = DEFAULT_INPUT_MODE
    device: str | None = None
    dtype: str | None = None

    def __post_init__(self) -> None:
        for name in ("model_id", "revision", "input_mode"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise TypeError(f"{name} must be a non-empty string")
        if self.tokenizer_revision is not None and (
            not isinstance(self.tokenizer_revision, str)
            or not self.tokenizer_revision
        ):
            raise TypeError(
                "tokenizer_revision must be a non-empty string or None"
            )
        if type(self.max_new_tokens) is not int or self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer")
        if self.enable_thinking is not False:
            raise ValueError("enable_thinking must remain False")
        if self.do_sample is not False:
            raise ValueError("do_sample must remain False")
        if self.num_beams != 1 or type(self.num_beams) is not int:
            raise ValueError("num_beams must remain 1")
        if self.quantization is not None and not isinstance(
            self.quantization, str
        ):
            raise TypeError("quantization must be a string or None")
        if self.device not in (None, "cuda", "cpu"):
            raise ValueError("device must be cuda or cpu")
        if self.dtype not in (None, "bfloat16", "float16", "float32"):
            raise ValueError("dtype must be bfloat16, float16, or float32")

    def cache_configuration(self) -> dict[str, Any]:
        """Return the complete configuration represented in cache keys."""
        configuration = asdict(self)
        # Preserve compatibility with old no-options checkpoints; explicit
        # runtime changes must invalidate scores instead of reusing them.
        for name in ("device", "dtype"):
            if configuration[name] is None:
                configuration.pop(name)
        return {
            **configuration,
            "tokenizer_revision": self.tokenizer_revision or self.revision,
            "prompt_version": PROMPT_VERSION,
            "prompt_hash": judge_prompt_hash(),
            "schema_version": SCHEMA_VERSION,
        }


def judge_prompt_hash() -> str:
    """Hash the current message template independently of real judge inputs."""
    messages = build_judge_messages(*_PROMPT_HASH_INPUTS)
    return _sha256_json(messages)


def judge_cache_key(result: dict, config: JudgeRunConfig) -> str:
    """Build a stable cache key for one normalized answer-evaluation record."""
    missing = _CACHE_RECORD_FIELDS - result.keys()
    if missing:
        raise ValueError(
            "result missing cache fields: " + ", ".join(sorted(missing))
        )

    material = {
        "question_id": result["question_id"],
        "question_text_hash": _sha256_text(result["question_text"]),
        "reference_answer_hash": _sha256_text(result["reference_answer"]),
        "generated_answer_hash": _optional_text_hash(
            result["generated_answer"]
        ),
        "answerable": result["answerable"],
        "generation_status": result["generation_status"],
        "method": result["method"],
        "retrieval_regime": result["retrieval_regime"],
        "judge_configuration": config.cache_configuration(),
    }
    return _sha256_json(material)


def run_judge_batch(
    results: list[dict],
    *,
    backend: Any,
    config: JudgeRunConfig,
    checkpoint_path: str | Path,
) -> list[dict]:
    """Evaluate records with immediate checkpointing and completed-result reuse."""
    _validate_backend_configuration(backend, config)
    checkpoint = Path(checkpoint_path)
    completed = load_completed_judgments(checkpoint)
    config_fingerprint = _sha256_json(config.cache_configuration())
    enriched = []

    for result in results:
        cache_key = judge_cache_key(result, config)
        cached = completed.get(cache_key)
        if (
            cached is not None
            and cached["config_fingerprint"] == config_fingerprint
        ):
            evaluation = deepcopy(cached["judge_evaluation"])
            enriched.append({**result, "judge_evaluation": evaluation})
            continue

        judged = evaluate_judgments([result], backend=backend)[0]
        evaluation = judged["judge_evaluation"]
        enriched.append(judged)

        if evaluation["status"].startswith("skipped_"):
            continue

        checkpoint_row = {
            "checkpoint_version": CHECKPOINT_VERSION,
            "cache_key": cache_key,
            "config_fingerprint": config_fingerprint,
            "question_id": result["question_id"],
            "method": result["method"],
            "retrieval_regime": result["retrieval_regime"],
            "judge_evaluation": evaluation,
        }
        _append_checkpoint_row(checkpoint, checkpoint_row)

    return enriched


def _validate_backend_configuration(
    backend: Any,
    config: JudgeRunConfig,
) -> None:
    expected = {
        "model_id": config.model_id,
        "revision": config.revision,
        "tokenizer_revision": config.tokenizer_revision or config.revision,
        "max_new_tokens": config.max_new_tokens,
    }
    for attribute, expected_value in expected.items():
        if hasattr(backend, attribute):
            actual_value = getattr(backend, attribute)
            if actual_value != expected_value:
                raise ValueError(
                    f"backend {attribute}={actual_value!r} does not match "
                    f"judge config value {expected_value!r}"
                )


def load_completed_judgments(checkpoint_path: str | Path) -> dict[str, dict]:
    """Load only reusable completed judgments from a JSONL checkpoint."""
    checkpoint = Path(checkpoint_path)
    if not checkpoint.exists():
        return {}

    completed = {}
    identities = {}
    with checkpoint.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                _validate_checkpoint_row(row)
            except (json.JSONDecodeError, CheckpointError, TypeError) as error:
                warnings.warn(
                    f"ignoring malformed checkpoint row {line_number}: {error}",
                    CheckpointWarning,
                    stacklevel=2,
                )
                continue

            cache_key = row["cache_key"]
            identity = (
                row["question_id"],
                row["method"],
                row["retrieval_regime"],
                row["config_fingerprint"],
            )
            previous_identity = identities.setdefault(cache_key, identity)
            if previous_identity != identity:
                raise CheckpointError(
                    f"conflicting checkpoint identity for cache key {cache_key}"
                )

            evaluation = row["judge_evaluation"]
            if evaluation["status"] != "complete":
                continue
            try:
                _validate_completed_evaluation(evaluation)
            except CheckpointError as error:
                warnings.warn(
                    f"ignoring incomplete checkpoint row {line_number}: {error}",
                    CheckpointWarning,
                    stacklevel=2,
                )
                continue

            previous = completed.get(cache_key)
            if previous is not None and previous != row:
                raise CheckpointError(
                    f"conflicting completed judgments for cache key {cache_key}"
                )
            completed[cache_key] = row
    return completed


def _validate_checkpoint_row(row: Any) -> None:
    if not isinstance(row, dict):
        raise CheckpointError("checkpoint row must be an object")
    required = {
        "checkpoint_version",
        "cache_key",
        "config_fingerprint",
        "question_id",
        "method",
        "retrieval_regime",
        "judge_evaluation",
    }
    missing = required - row.keys()
    if missing:
        raise CheckpointError(
            "checkpoint row missing fields: " + ", ".join(sorted(missing))
        )
    if row["checkpoint_version"] != CHECKPOINT_VERSION:
        raise CheckpointError("unsupported checkpoint version")
    for field in ("cache_key", "config_fingerprint"):
        value = row[field]
        if not isinstance(value, str) or not _is_sha256(value):
            raise CheckpointError(f"{field} must be a SHA-256 hex digest")
    if not isinstance(row["question_id"], str) or not row["question_id"]:
        raise CheckpointError("question_id must be a non-empty string")
    if not isinstance(row["judge_evaluation"], dict):
        raise CheckpointError("judge_evaluation must be an object")
    if not isinstance(row["judge_evaluation"].get("status"), str):
        raise CheckpointError("judge_evaluation status must be a string")


def _validate_completed_evaluation(evaluation: dict) -> None:
    raw_response = evaluation.get("raw_response")
    if not isinstance(raw_response, str):
        raise CheckpointError("completed judgment must preserve raw_response")
    if evaluation.get("prompt_version") != PROMPT_VERSION:
        raise CheckpointError("completed judgment has a different prompt version")
    if evaluation.get("schema_version") != SCHEMA_VERSION:
        raise CheckpointError("completed judgment has a different schema version")
    try:
        parsed = parse_judge_response(raw_response)
    except (ValueError, TypeError) as error:
        raise CheckpointError("completed raw_response is not reusable") from error
    for field, value in parsed.items():
        if evaluation.get(field) != value:
            raise CheckpointError(
                f"completed judgment field {field!r} disagrees with raw_response"
            )


def _append_checkpoint_row(checkpoint: Path, row: dict) -> None:
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(row, ensure_ascii=False, sort_keys=True).encode("utf-8")
    with checkpoint.open("ab+") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        if size:
            handle.seek(-1, os.SEEK_END)
            if handle.read(1) != b"\n":
                handle.seek(0, os.SEEK_END)
                handle.write(b"\n")
        handle.seek(0, os.SEEK_END)
        handle.write(encoded + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def _optional_text_hash(value: Any) -> str | None:
    if value is None:
        return None
    return _sha256_text(value)


def _sha256_text(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError("cache text inputs must be strings")
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)
