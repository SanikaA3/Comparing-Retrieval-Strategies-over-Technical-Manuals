"""Canonical JSONL input handling for answer predictions."""

import json
from collections.abc import Iterable, Mapping
from pathlib import Path

from evaluation.answer.evaluate_answers import load_answer_questions


CANONICAL_PREDICTION_FIELDS = frozenset(
    {
        "question_id",
        "method",
        "retrieval_regime",
        "generated_answer",
        "generation_status",
    }
)
OPTIONAL_PREDICTION_FIELDS = frozenset({"metadata"})
GENERATION_STATUSES = frozenset({"success", "failed"})


class PredictionFileError(ValueError):
    """Raised when a canonical prediction file violates its input contract."""


def load_canonical_predictions(
    path: str | Path,
    *,
    questions: Iterable[Mapping] | None = None,
) -> list[dict]:
    """Load and validate one experiment's canonical prediction JSONL file."""
    source = Path(path)
    benchmark_questions = (
        load_answer_questions() if questions is None else list(questions)
    )
    valid_question_ids = _question_ids(benchmark_questions)

    predictions = []
    seen_question_ids = set()
    experiment_identity = None

    with source.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            location = f"{source}:{line_number}"
            if not line.strip():
                raise PredictionFileError(f"{location}: blank JSONL row")

            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise PredictionFileError(
                    f"{location}: malformed JSON: {error.msg}"
                ) from error

            if not isinstance(row, dict):
                raise PredictionFileError(
                    f"{location}: prediction row must be a JSON object"
                )

            fields = set(row)
            missing = CANONICAL_PREDICTION_FIELDS - fields
            unknown = fields - (
                CANONICAL_PREDICTION_FIELDS | OPTIONAL_PREDICTION_FIELDS
            )
            if missing:
                raise PredictionFileError(
                    f"{location}: missing required fields: "
                    f"{', '.join(sorted(missing))}"
                )
            if unknown:
                raise PredictionFileError(
                    f"{location}: unknown top-level fields: "
                    f"{', '.join(sorted(unknown))}"
                )

            question_id = _nonempty_string(
                row["question_id"],
                "question_id",
                location,
            )
            method = _nonempty_string(row["method"], "method", location)
            retrieval_regime = _nonempty_string(
                row["retrieval_regime"],
                "retrieval_regime",
                location,
            )
            generated_answer = row["generated_answer"]
            if not isinstance(generated_answer, str):
                raise PredictionFileError(
                    f"{location}: generated_answer must be a string"
                )

            generation_status = row["generation_status"]
            if generation_status not in GENERATION_STATUSES or not isinstance(
                generation_status, str
            ):
                allowed = ", ".join(sorted(GENERATION_STATUSES))
                raise PredictionFileError(
                    f"{location}: generation_status must be one of: {allowed}"
                )

            if "metadata" in row and not isinstance(row["metadata"], dict):
                raise PredictionFileError(
                    f"{location}: metadata must be a JSON object"
                )
            if question_id not in valid_question_ids:
                raise PredictionFileError(
                    f"{location}: unknown benchmark question_id: {question_id}"
                )
            if question_id in seen_question_ids:
                raise PredictionFileError(
                    f"{location}: duplicate question_id: {question_id}"
                )

            identity = (method, retrieval_regime)
            if experiment_identity is None:
                experiment_identity = identity
            elif identity != experiment_identity:
                expected_method, expected_regime = experiment_identity
                raise PredictionFileError(
                    f"{location}: mixed experiment identity; expected "
                    f"method={expected_method!r}, "
                    f"retrieval_regime={expected_regime!r}"
                )

            prediction = {
                "question_id": question_id,
                "method": method,
                "retrieval_regime": retrieval_regime,
                "generated_answer": generated_answer,
                "generation_success": generation_status == "success",
            }
            if "metadata" in row:
                prediction["metadata"] = row["metadata"]

            predictions.append(prediction)
            seen_question_ids.add(question_id)

    if not predictions:
        raise PredictionFileError(
            f"{source}: prediction file is empty; experiment identity is unknown"
        )
    return predictions


def _question_ids(questions: Iterable[Mapping]) -> set[str]:
    question_ids = set()
    for index, question in enumerate(questions):
        if not isinstance(question, Mapping):
            raise TypeError(f"question {index} must be a mapping")
        question_id = question.get("question_id")
        if not isinstance(question_id, str) or not question_id:
            raise TypeError(f"question {index} must have a non-empty question_id")
        question_ids.add(question_id)
    return question_ids


def _nonempty_string(value: object, field: str, location: str) -> str:
    if not isinstance(value, str) or not value:
        raise PredictionFileError(
            f"{location}: {field} must be a non-empty string"
        )
    return value
