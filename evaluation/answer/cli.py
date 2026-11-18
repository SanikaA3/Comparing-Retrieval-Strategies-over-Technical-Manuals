"""Command-line entry point for answer-quality evaluation."""

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

from evaluation.answer.abstention import (
    aggregate_abstention_results,
    evaluate_abstentions,
)
from evaluation.answer.evaluate_answers import (
    aggregate_lexical_by,
    aggregate_lexical_results,
    aggregate_manual_macro,
    evaluate_predictions,
    load_answer_questions,
)
from evaluation.answer.prediction_io import (
    PredictionFileError,
    load_canonical_predictions,
)


PREDICTION_SCHEMA_VERSION = "canonical-answer-prediction-v1"
DEFAULT_JUDGE_MODEL_ID = "Qwen/Qwen3-8B"
DEFAULT_JUDGE_MAX_NEW_TOKENS = 256
DEFAULT_JUDGE_PASS_THRESHOLD = 4
_EXACT_REVISION_PATTERN = re.compile(r"[0-9a-fA-F]{40}")


class IncompleteEvaluationError(ValueError):
    """Raised when an official evaluation is missing eligible predictions."""


class JudgeConfigurationError(ValueError):
    """Raised when judge CLI settings are unsafe or internally inconsistent."""


class CalibrationFileError(ValueError):
    """Raised when a synthetic judge-calibration fixture is invalid."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate generated manual answers")
    subparsers = parser.add_subparsers(dest="command", required=True)

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="run lexical and abstention evaluation",
    )
    evaluate_parser.add_argument("--predictions", required=True, type=Path)
    evaluate_parser.add_argument("--output-dir", required=True, type=Path)
    evaluate_parser.add_argument(
        "--population",
        choices=("primary", "full", "full-answerable"),
        default="primary",
        help="declared scoring population; full-answerable is the gold-page B2 subset",
    )
    evaluate_parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="allow development reports with missing predictions",
    )
    evaluate_parser.add_argument(
        "--judge",
        action="store_true",
        help="run optional Qwen3 answer judging",
    )
    evaluate_parser.add_argument("--model-id", default=DEFAULT_JUDGE_MODEL_ID)
    evaluate_parser.add_argument("--revision")
    evaluate_parser.add_argument("--tokenizer-revision")
    _add_runtime_arguments(evaluate_parser)
    evaluate_parser.add_argument("--checkpoint", type=Path)
    evaluate_parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_JUDGE_MAX_NEW_TOKENS,
    )
    evaluate_parser.add_argument(
        "--pass-threshold",
        type=int,
        default=DEFAULT_JUDGE_PASS_THRESHOLD,
    )

    smoke_parser = subparsers.add_parser(
        "smoke-judge",
        help="run Qwen3 against the synthetic judge-calibration fixture",
    )
    smoke_parser.add_argument("--calibration", required=True, type=Path)
    smoke_parser.add_argument("--output-dir", required=True, type=Path)
    smoke_parser.add_argument("--model-id", default=DEFAULT_JUDGE_MODEL_ID)
    smoke_parser.add_argument("--revision", required=True)
    smoke_parser.add_argument("--tokenizer-revision")
    _add_runtime_arguments(smoke_parser)
    smoke_parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_JUDGE_MAX_NEW_TOKENS,
    )
    return parser


def _add_runtime_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"))


def _judge_model_kwargs(device: str | None, dtype: str | None) -> dict:
    """Keep optional inference imports out of ordinary evaluation."""
    if device not in (None, "cuda", "cpu"):
        raise JudgeConfigurationError("device must be cuda or cpu")
    if dtype not in (None, "bfloat16", "float16", "float32"):
        raise JudgeConfigurationError("dtype must be bfloat16, float16, or float32")
    options = {}
    if device is not None:
        # A fixed device map prevents automatic CPU/offload fallback.
        options["device_map"] = {"": device}
    if dtype is not None:
        options["torch_dtype"] = dtype
    return options


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "evaluate":
            run_evaluate(
                predictions_path=args.predictions,
                output_dir=args.output_dir,
                allow_incomplete=args.allow_incomplete,
                population=args.population,
                judge=args.judge,
                model_id=args.model_id,
                revision=args.revision,
                tokenizer_revision=args.tokenizer_revision,
                checkpoint_path=args.checkpoint,
                max_new_tokens=args.max_new_tokens,
                pass_threshold=args.pass_threshold,
                device=args.device,
                dtype=args.dtype,
            )
        elif args.command == "smoke-judge":
            run_smoke_judge(
                calibration_path=args.calibration,
                output_dir=args.output_dir,
                model_id=args.model_id,
                revision=args.revision,
                tokenizer_revision=args.tokenizer_revision,
                max_new_tokens=args.max_new_tokens,
                device=args.device,
                dtype=args.dtype,
            )
    except (
        CalibrationFileError,
        PredictionFileError,
        IncompleteEvaluationError,
        JudgeConfigurationError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except Exception as error:
        print(f"evaluation failed: {error}", file=sys.stderr)
        return 1
    return 0


def run_smoke_judge(
    *,
    calibration_path: str | Path,
    output_dir: str | Path,
    model_id: str = DEFAULT_JUDGE_MODEL_ID,
    revision: str,
    tokenizer_revision: str | None = None,
    max_new_tokens: int = DEFAULT_JUDGE_MAX_NEW_TOKENS,
    judge_backend: object | None = None,
    device: str | None = None,
    dtype: str | None = None,
) -> dict:
    """Run the real or injected judge over a synthetic calibration fixture."""
    _validate_exact_revision("revision", revision)
    if tokenizer_revision is not None:
        _validate_exact_revision("tokenizer_revision", tokenizer_revision)
    if not isinstance(model_id, str) or not model_id.strip():
        raise JudgeConfigurationError("model_id must be a non-empty string")
    if type(max_new_tokens) is not int or max_new_tokens <= 0:
        raise JudgeConfigurationError("max_new_tokens must be a positive integer")
    model_kwargs = _judge_model_kwargs(device, dtype)

    cases = _load_calibration_cases(calibration_path)

    # Imports stay local so ordinary lexical/abstention CLI use has no judge
    # runtime dependency.
    from evaluation.answer.llm_judge import (
        PROMPT_VERSION,
        SCHEMA_VERSION,
        evaluate_judgments,
    )

    if judge_backend is None:
        from evaluation.answer.judge_backends import TransformersJudgeBackend

        judge_backend = TransformersJudgeBackend(
            model_id=model_id,
            revision=revision,
            tokenizer_revision=tokenizer_revision,
            max_new_tokens=max_new_tokens,
            **({"model_kwargs": model_kwargs} if model_kwargs else {}),
        )
        judge_backend.load()

    judge_records = [
        {
            **case,
            "question_id": case["case_id"],
            "question_text": case["question"],
            "answerable": True,
            "generation_status": "success",
        }
        for case in cases
    ]
    judged = evaluate_judgments(judge_records, backend=judge_backend)
    per_case = [_add_calibration_comparison(record) for record in judged]
    report = _build_calibration_report(per_case)
    manifest = {
        "result_type": "synthetic_judge_calibration",
        "synthetic": True,
        "provisional_labels": True,
        "disclaimer": (
            "Synthetic calibration results; proposed human labels are review "
            "targets, not independently validated benchmark ground truth."
        ),
        "calibration_path": str(Path(calibration_path)),
        "calibration_cases": len(cases),
        "model_id": model_id,
        "revision": revision,
        "tokenizer_revision": tokenizer_revision or revision,
        "device": device,
        "dtype": dtype,
        "prompt_version": PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "decoding": {
            "enable_thinking": False,
            "do_sample": False,
            "num_beams": 1,
            "max_new_tokens": max_new_tokens,
        },
        "completed_judgments": report["counts"]["completed"],
        "failed_judgments": report["counts"]["failed"],
        "completion_coverage": report["coverage"],
    }

    destination = Path(output_dir)
    _atomic_write_jsonl(destination / "calibration_per_case.jsonl", per_case)
    _atomic_write_json(destination / "calibration_report.json", report)
    _atomic_write_json(destination / "calibration_manifest.json", manifest)
    return {
        "results": per_case,
        "report": report,
        "manifest": manifest,
    }


def _load_calibration_cases(path: str | Path) -> list[dict]:
    from evaluation.answer.llm_judge import ERROR_TYPES, SCORE_LABELS

    calibration_path = Path(path)
    try:
        lines = calibration_path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise CalibrationFileError(
            f"{calibration_path}: unable to read calibration file: {error}"
        ) from error

    required_fields = {
        "case_id",
        "synthetic",
        "question",
        "reference_answer",
        "generated_answer",
        "proposed_human_score",
        "proposed_human_label",
        "error_types",
        "has_unsupported_claim",
        "review_note",
    }
    cases = []
    seen_ids = set()
    for line_number, line in enumerate(lines, start=1):
        location = f"{calibration_path}: line {line_number}"
        if not line.strip():
            raise CalibrationFileError(f"{location}: blank rows are not allowed")
        try:
            case = json.loads(line)
        except json.JSONDecodeError as error:
            raise CalibrationFileError(
                f"{location}: malformed JSON: {error.msg}"
            ) from error
        if not isinstance(case, dict):
            raise CalibrationFileError(f"{location}: row must be a JSON object")
        if set(case) != required_fields:
            missing = sorted(required_fields - case.keys())
            unknown = sorted(case.keys() - required_fields)
            details = []
            if missing:
                details.append("missing fields: " + ", ".join(missing))
            if unknown:
                details.append("unknown fields: " + ", ".join(unknown))
            raise CalibrationFileError(f"{location}: {'; '.join(details)}")

        case_id = case["case_id"]
        if not isinstance(case_id, str) or not case_id.strip():
            raise CalibrationFileError(
                f"{location}: case_id must be a non-empty string"
            )
        if case_id in seen_ids:
            raise CalibrationFileError(
                f"{location}: duplicate case_id {case_id!r}"
            )
        seen_ids.add(case_id)
        if case["synthetic"] is not True:
            raise CalibrationFileError(f"{location}: synthetic must be true")
        for field in (
            "question",
            "reference_answer",
            "generated_answer",
            "review_note",
        ):
            if not isinstance(case[field], str) or not case[field].strip():
                raise CalibrationFileError(
                    f"{location}: {field} must be a non-empty string"
                )
        score = case["proposed_human_score"]
        if type(score) is not int or score not in SCORE_LABELS:
            raise CalibrationFileError(
                f"{location}: proposed_human_score must be from 1 through 5"
            )
        if case["proposed_human_label"] != SCORE_LABELS[score]:
            raise CalibrationFileError(
                f"{location}: proposed_human_label does not match score"
            )
        error_types = case["error_types"]
        if (
            not isinstance(error_types, list)
            or any(not isinstance(value, str) for value in error_types)
            or len(error_types) != len(set(error_types))
            or not set(error_types) <= ERROR_TYPES
        ):
            raise CalibrationFileError(
                f"{location}: error_types must contain unique rubric values"
            )
        if type(case["has_unsupported_claim"]) is not bool:
            raise CalibrationFileError(
                f"{location}: has_unsupported_claim must be a boolean"
            )
        cases.append(case)

    if not cases:
        raise CalibrationFileError(
            f"{calibration_path}: calibration file must contain at least one case"
        )
    return cases


def _add_calibration_comparison(record: dict) -> dict:
    evaluation = record["judge_evaluation"]
    if evaluation["status"] != "complete":
        comparison = {
            "exact_score_agreement": None,
            "within_one_point": None,
            "absolute_score_difference": None,
        }
    else:
        difference = abs(
            evaluation["score"] - record["proposed_human_score"]
        )
        comparison = {
            "exact_score_agreement": difference == 0,
            "within_one_point": difference <= 1,
            "absolute_score_difference": difference,
        }
    return {**record, "calibration_comparison": comparison}


def _build_calibration_report(results: list[dict]) -> dict:
    from evaluation.answer.llm_judge import JUDGE_STATUSES

    status_counts = {status: 0 for status in JUDGE_STATUSES}
    completed = []
    disagreements = []
    for result in results:
        evaluation = result["judge_evaluation"]
        status = evaluation["status"]
        status_counts[status] += 1
        if status != "complete":
            continue
        completed.append(result)
        comparison = result["calibration_comparison"]
        if not comparison["exact_score_agreement"]:
            disagreements.append(
                {
                    "case_id": result["case_id"],
                    "proposed_human_score": result["proposed_human_score"],
                    "judge_score": evaluation["score"],
                    "score_difference": (
                        evaluation["score"] - result["proposed_human_score"]
                    ),
                    "judge_label": evaluation["label"],
                    "judge_rationale": evaluation["rationale"],
                    "review_note": result["review_note"],
                }
            )

    total = len(results)
    complete_count = len(completed)
    exact_count = sum(
        result["calibration_comparison"]["exact_score_agreement"]
        for result in completed
    )
    within_one_count = sum(
        result["calibration_comparison"]["within_one_point"]
        for result in completed
    )
    absolute_differences = [
        result["calibration_comparison"]["absolute_score_difference"]
        for result in completed
    ]
    return {
        "result_type": "synthetic_judge_calibration",
        "synthetic": True,
        "provisional_labels": True,
        "counts": {
            "total_cases": total,
            "completed": complete_count,
            "failed": total - complete_count,
            "status_counts": status_counts,
        },
        "coverage": _rate(complete_count, total),
        "agreement": {
            "exact_score": _rate(exact_count, complete_count),
            "within_one_point": _rate(within_one_count, complete_count),
            "mean_absolute_score_difference": {
                "value": (
                    sum(absolute_differences) / complete_count
                    if complete_count
                    else None
                ),
                "denominator": complete_count,
            },
        },
        "disagreements_for_human_review": disagreements,
    }


def _rate(numerator: int, denominator: int) -> dict:
    return {
        "value": numerator / denominator if denominator else None,
        "numerator": numerator,
        "denominator": denominator,
    }


def run_evaluate(
    *,
    predictions_path: str | Path,
    output_dir: str | Path,
    allow_incomplete: bool = False,
    judge: bool = False,
    model_id: str = DEFAULT_JUDGE_MODEL_ID,
    revision: str | None = None,
    tokenizer_revision: str | None = None,
    checkpoint_path: str | Path | None = None,
    max_new_tokens: int = DEFAULT_JUDGE_MAX_NEW_TOKENS,
    pass_threshold: int = DEFAULT_JUDGE_PASS_THRESHOLD,
    judge_backend: object | None = None,
    population: str = "primary",
    device: str | None = None,
    dtype: str | None = None,
) -> dict:
    """Run answer evaluation and optionally enrich it with Qwen3 judgments."""
    if population not in ("primary", "full", "full-answerable"):
        raise JudgeConfigurationError(
            "population must be primary, full, or full-answerable"
        )
    _judge_model_kwargs(device, dtype)
    if not judge and (device is not None or dtype is not None):
        raise JudgeConfigurationError("--device and --dtype require --judge")
    primary_questions = load_answer_questions()
    questions = [
        question
        for question in primary_questions
        if population == "primary"
        or (
            question["scoring"] == "full"
            and (population == "full" or question["answerable"])
        )
    ]
    source_predictions = load_canonical_predictions(
        predictions_path,
        questions=primary_questions,
    )
    selected_ids = {question["question_id"] for question in questions}
    predictions = [
        prediction
        for prediction in source_predictions
        if prediction["question_id"] in selected_ids
    ]

    submitted_ids = {prediction["question_id"] for prediction in predictions}
    missing_ids = [
        question["question_id"]
        for question in questions
        if question["question_id"] not in submitted_ids
    ]
    if missing_ids and not allow_incomplete:
        examples = ", ".join(missing_ids[:5])
        raise IncompleteEvaluationError(
            f"missing predictions for {len(missing_ids)} of "
            f"{len(questions)} eligible questions; example IDs: {examples}; "
            "use --allow-incomplete only for development runs"
        )

    method = source_predictions[0]["method"]
    retrieval_regime = source_predictions[0]["retrieval_regime"]
    lexical_results = evaluate_predictions(
        predictions,
        questions=questions,
        require_complete=False,
    )
    results = evaluate_abstentions(lexical_results)

    successful_generations = sum(
        prediction["generation_success"] for prediction in predictions
    )
    failed_generations = len(predictions) - successful_generations
    evaluation_complete = not missing_ids
    manifest = {
        "prediction_path": str(Path(predictions_path)),
        "prediction_schema_version": PREDICTION_SCHEMA_VERSION,
        "method": method,
        "retrieval_regime": retrieval_regime,
        "population": population,
        "population_question_ids_sha256": hashlib.sha256(
            "\n".join(sorted(selected_ids)).encode("utf-8")
        ).hexdigest(),
        "population_answerable": sum(question["answerable"] for question in questions),
        "population_unanswerable": sum(not question["answerable"] for question in questions),
        "expected_predictions": len(questions),
        "source_predictions": len(source_predictions),
        "ignored_predictions": len(source_predictions) - len(predictions),
        "submitted_predictions": len(predictions),
        "missing_predictions": len(missing_ids),
        "missing_prediction_example_ids": missing_ids[:5],
        "successful_generations": successful_generations,
        "failed_generations": failed_generations,
        "allow_incomplete": allow_incomplete,
        "evaluation_complete": evaluation_complete,
        "official_report_ready": evaluation_complete,
    }
    lexical_report = _build_lexical_report(
        results,
        method=method,
        retrieval_regime=retrieval_regime,
    )
    abstention_report = _build_abstention_report(
        results,
        method=method,
        retrieval_regime=retrieval_regime,
    )
    lexical_report["population"] = population
    abstention_report["population"] = population

    destination = Path(output_dir)
    judge_report = None
    resolved_checkpoint = None
    if judge:
        resolved_checkpoint = _resolve_judge_checkpoint(
            destination,
            checkpoint_path,
        )
        results, judge_report = _run_judge_evaluation(
            results,
            model_id=model_id,
            revision=revision,
            tokenizer_revision=tokenizer_revision,
            checkpoint_path=resolved_checkpoint,
            max_new_tokens=max_new_tokens,
            pass_threshold=pass_threshold,
            backend=judge_backend,
            device=device,
            dtype=dtype,
        )
        _add_judge_manifest_fields(
            manifest,
            judge_report=judge_report,
            model_id=model_id,
            revision=revision,
            tokenizer_revision=tokenizer_revision,
            checkpoint_path=resolved_checkpoint,
            max_new_tokens=max_new_tokens,
            pass_threshold=pass_threshold,
            device=device,
            dtype=dtype,
        )
        judge_report["population"] = population

    _atomic_write_jsonl(destination / "per_question.jsonl", results)
    _atomic_write_json(destination / "lexical_report.json", lexical_report)
    _atomic_write_json(destination / "abstention_report.json", abstention_report)
    if judge_report is not None:
        _atomic_write_json(destination / "judge_report.json", judge_report)
    else:
        # A lexical-only rerun must not leave an old judge report attached to
        # newer predictions. Compatible judge checkpoints are kept for reuse.
        (destination / "judge_report.json").unlink(missing_ok=True)
    _atomic_write_json(destination / "evaluation_manifest.json", manifest)
    output = {
        "results": results,
        "manifest": manifest,
        "lexical_report": lexical_report,
        "abstention_report": abstention_report,
    }
    if judge_report is not None:
        output["judge_report"] = judge_report
    return output


def _run_judge_evaluation(
    results: list[dict],
    *,
    model_id: str,
    revision: str | None,
    tokenizer_revision: str | None,
    checkpoint_path: Path,
    max_new_tokens: int,
    pass_threshold: int,
    backend: object | None,
    device: str | None = None,
    dtype: str | None = None,
) -> tuple[list[dict], dict]:
    _validate_exact_revision("revision", revision)
    if tokenizer_revision is not None:
        _validate_exact_revision("tokenizer_revision", tokenizer_revision)
    if not isinstance(model_id, str) or not model_id.strip():
        raise JudgeConfigurationError("model_id must be a non-empty string")
    if type(max_new_tokens) is not int or max_new_tokens <= 0:
        raise JudgeConfigurationError("max_new_tokens must be a positive integer")
    if type(pass_threshold) is not int or not 1 <= pass_threshold <= 5:
        raise JudgeConfigurationError("pass_threshold must be an integer from 1 to 5")
    model_kwargs = _judge_model_kwargs(device, dtype)

    # Judge modules and their optional runtime are intentionally absent from
    # the default non-judge import path.
    from evaluation.answer.llm_judge import aggregate_judge_report
    from evaluation.answer.run_llm_judge import JudgeRunConfig, run_judge_batch

    config = JudgeRunConfig(
        model_id=model_id,
        revision=revision,
        tokenizer_revision=tokenizer_revision,
        max_new_tokens=max_new_tokens,
        device=device,
        dtype=dtype,
    )
    if backend is None:
        from evaluation.answer.judge_backends import TransformersJudgeBackend

        backend = TransformersJudgeBackend(
            model_id=model_id,
            revision=revision,
            tokenizer_revision=tokenizer_revision,
            max_new_tokens=max_new_tokens,
            **({"model_kwargs": model_kwargs} if model_kwargs else {}),
        )
        # Fail the entire run clearly if the optional runtime or model cannot
        # load. Per-question inference failures remain record-level outcomes.
        backend.load()

    judged_results = run_judge_batch(
        results,
        backend=backend,
        config=config,
        checkpoint_path=checkpoint_path,
    )
    report = aggregate_judge_report(
        judged_results,
        pass_threshold=pass_threshold,
    )
    return judged_results, report


def _validate_exact_revision(name: str, value: str | None) -> None:
    if not isinstance(value, str) or not _EXACT_REVISION_PATTERN.fullmatch(value):
        raise JudgeConfigurationError(
            f"{name} must be an explicit 40-character checkpoint commit hash"
        )


def _resolve_judge_checkpoint(
    output_dir: Path,
    checkpoint_path: str | Path | None,
) -> Path:
    checkpoint = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else output_dir / "judge_checkpoint.jsonl"
    )
    report_paths = {
        output_dir / "per_question.jsonl",
        output_dir / "evaluation_manifest.json",
        output_dir / "lexical_report.json",
        output_dir / "abstention_report.json",
        output_dir / "judge_report.json",
    }
    if checkpoint.absolute() in {path.absolute() for path in report_paths}:
        raise JudgeConfigurationError(
            "judge checkpoint path must not overwrite an evaluation report"
        )
    return checkpoint


def _add_judge_manifest_fields(
    manifest: dict,
    *,
    judge_report: dict,
    model_id: str,
    revision: str,
    tokenizer_revision: str | None,
    checkpoint_path: Path,
    max_new_tokens: int,
    pass_threshold: int,
    device: str | None = None,
    dtype: str | None = None,
) -> None:
    experiment = judge_report["experiments"][0]
    overall = experiment["overall"]
    counts = overall["counts"]
    status_counts = counts["status_counts"]
    failure_counts = {
        status: status_counts[status]
        for status in ("inference_error", "invalid_json", "schema_error")
    }
    eligible = counts["eligible_judgments"]
    completed = counts["completed_judgments"]
    judge_complete = completed == eligible
    manifest.update(
        {
            "judge_enabled": True,
            "judge_configuration": {
                "model_id": model_id,
                "revision": revision,
                "tokenizer_revision": tokenizer_revision or revision,
                "device": device,
                "dtype": dtype,
                "max_new_tokens": max_new_tokens,
                "enable_thinking": False,
                "do_sample": False,
                "num_beams": 1,
                "pass_threshold": pass_threshold,
                "checkpoint_path": str(checkpoint_path),
            },
            "judge_eligible_responses": eligible,
            "judge_completed_responses": completed,
            "judge_completion_coverage": overall["coverage"]["completion_rate"],
            "judge_failure_counts": failure_counts,
            "judge_evaluation_complete": judge_complete,
            "judge_report_ready": judge_complete,
            "official_report_ready": (
                manifest["evaluation_complete"] and judge_complete
            ),
        }
    )


def _build_lexical_report(
    results: list[dict],
    *,
    method: str,
    retrieval_regime: str,
) -> dict:
    strict_results = [
        result for result in results if result["answerable"] and result["strict"]
    ]
    non_strict_results = [
        result
        for result in results
        if result["answerable"] and not result["strict"]
    ]
    return {
        "method": method,
        "retrieval_regime": retrieval_regime,
        "overall": aggregate_lexical_results(results),
        "by_strict": {
            "strict": aggregate_lexical_results(strict_results),
            "non_strict": aggregate_lexical_results(non_strict_results),
        },
        "by_category": aggregate_lexical_by(results, "category"),
        "by_manual": aggregate_lexical_by(results, "doc_id"),
        "by_scoring": aggregate_lexical_by(results, "scoring"),
        "manual_macro": aggregate_manual_macro(results),
    }


def _build_abstention_report(
    results: list[dict],
    *,
    method: str,
    retrieval_regime: str,
) -> dict:
    answerable_strict = [
        result for result in results if result["answerable"] and result["strict"]
    ]
    answerable_non_strict = [
        result
        for result in results
        if result["answerable"] and not result["strict"]
    ]
    return {
        "method": method,
        "retrieval_regime": retrieval_regime,
        "primary": aggregate_abstention_results(results),
        "full_only_sensitivity": aggregate_abstention_results(
            results,
            scoring="full",
        ),
        "by_strict": {
            "strict": aggregate_abstention_results(answerable_strict),
            "non_strict": aggregate_abstention_results(answerable_non_strict),
        },
        "by_category": _aggregate_abstention_by(results, "category"),
        "by_manual": _aggregate_abstention_by(results, "doc_id"),
        "by_scoring": _aggregate_abstention_by(results, "scoring"),
    }


def _aggregate_abstention_by(results: list[dict], field: str) -> dict:
    grouped = {}
    for result in results:
        grouped.setdefault(result[field], []).append(result)
    return {
        value: aggregate_abstention_results(group)
        for value, group in grouped.items()
    }


def _atomic_write_json(path: Path, value: object) -> None:
    _atomic_write_text(
        path,
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )


def _atomic_write_jsonl(path: Path, rows: list[dict]) -> None:
    text = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
        for row in rows
    )
    _atomic_write_text(path, text)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
