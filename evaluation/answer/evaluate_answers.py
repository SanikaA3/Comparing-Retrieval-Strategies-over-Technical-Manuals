"""Batch answer evaluation over the normalized TechManualQA questions."""

from collections.abc import Iterable, Mapping

import corpus

from evaluation.answer.lexical_metrics import (
    contains_match,
    exact_match,
    rouge_l_scores,
    token_f1,
)


ANSWER_SCORING_MODES = frozenset({"full", "answers_only"})
REQUIRED_PREDICTION_FIELDS = frozenset(
    {
        "question_id",
        "generated_answer",
        "generation_success",
        "method",
        "retrieval_regime",
    }
)
LEXICAL_METRIC_NAMES = (
    "exact_match",
    "contains_match",
    "rouge_l_precision",
    "rouge_l_recall",
    "rouge_l_f1",
    "token_f1",
)


def load_answer_questions() -> list[dict]:
    """Load questions eligible for answer evaluation through ``corpus.py``."""
    return [
        question
        for question in corpus.load_questions()
        if question["scoring"] in ANSWER_SCORING_MODES
    ]


def index_predictions(
    predictions: Iterable[Mapping],
    valid_question_ids: set[str],
) -> dict[str, dict]:
    """Validate one experiment's predictions and index them by question ID."""
    indexed = {}
    for row_number, prediction in enumerate(predictions, start=1):
        if not isinstance(prediction, Mapping):
            raise TypeError(f"prediction row {row_number} must be a mapping")

        missing_fields = REQUIRED_PREDICTION_FIELDS - prediction.keys()
        if missing_fields:
            fields = ", ".join(sorted(missing_fields))
            raise ValueError(f"prediction row {row_number} missing fields: {fields}")

        question_id = prediction["question_id"]
        if not isinstance(question_id, str) or not question_id:
            raise TypeError("question_id must be a non-empty string")
        if question_id not in valid_question_ids:
            raise ValueError(f"unknown question_id: {question_id}")
        if question_id in indexed:
            raise ValueError(f"duplicate prediction for question_id: {question_id}")

        if not isinstance(prediction["generated_answer"], str):
            raise TypeError("generated_answer must be a string")
        if not isinstance(prediction["generation_success"], bool):
            raise TypeError("generation_success must be a bool")
        if not isinstance(prediction["method"], str) or not prediction["method"]:
            raise TypeError("method must be a non-empty string")
        if (
            not isinstance(prediction["retrieval_regime"], str)
            or not prediction["retrieval_regime"]
        ):
            raise TypeError("retrieval_regime must be a non-empty string")
        if "metadata" in prediction and not isinstance(prediction["metadata"], Mapping):
            raise TypeError("metadata must be a mapping when supplied")

        indexed[question_id] = dict(prediction)
    return indexed


def evaluate_question(question: dict, prediction: dict | None) -> dict:
    """Evaluate one normalized benchmark question and optional prediction."""
    if prediction is None:
        generated_answer = None
        generation_success = False
        generation_status = "missing_prediction"
        method = None
        retrieval_regime = None
        metadata = None
    else:
        generated_answer = prediction["generated_answer"]
        generation_success = prediction["generation_success"]
        generation_status = "success" if generation_success else "failed"
        method = prediction["method"]
        retrieval_regime = prediction["retrieval_regime"]
        metadata = prediction.get("metadata")

    lexical_scores = None
    if generation_success and question["answerable"]:
        reference = question["gt_answer_snippet"]
        lexical_scores = {
            "exact_match": exact_match(reference, generated_answer),
            "contains_match": contains_match(reference, generated_answer),
            **rouge_l_scores(reference, generated_answer),
            "token_f1": token_f1(reference, generated_answer),
        }

    return {
        "question_id": question["question_id"],
        "question_text": question["question_text"],
        "reference_answer": question["gt_answer_snippet"],
        "generated_answer": generated_answer,
        "doc_id": question["doc"],
        "category": question["category"],
        "answerable": question["answerable"],
        "strict": question["strict"],
        "scoring": question["scoring"],
        "method": method,
        "retrieval_regime": retrieval_regime,
        "generation_status": generation_status,
        "generation_success": generation_success,
        "lexical_scores": lexical_scores,
        "metadata": metadata,
    }


def evaluate_predictions(
    predictions: list[dict],
    *,
    questions: list[dict] | None = None,
    require_complete: bool = False,
) -> list[dict]:
    """Evaluate one experiment's predictions in benchmark-question order."""
    if questions is None:
        eligible_questions = load_answer_questions()
    else:
        eligible_questions = [
            question
            for question in questions
            if question["scoring"] in ANSWER_SCORING_MODES
        ]

    valid_question_ids = {
        question["question_id"] for question in eligible_questions
    }
    predictions_by_id = index_predictions(predictions, valid_question_ids)

    missing_ids = [
        question["question_id"]
        for question in eligible_questions
        if question["question_id"] not in predictions_by_id
    ]
    if require_complete and missing_ids:
        examples = ", ".join(missing_ids[:5])
        raise ValueError(
            f"missing predictions for {len(missing_ids)} eligible questions; "
            f"example IDs: {examples}"
        )

    return [
        evaluate_question(
            question,
            predictions_by_id.get(question["question_id"]),
        )
        for question in eligible_questions
    ]


def aggregate_lexical_results(results: list[dict]) -> dict:
    """Aggregate one result group using successfully scored answerable rows."""
    scored_results = [
        result
        for result in results
        if result["answerable"]
        and result["generation_status"] == "success"
        and result["lexical_scores"] is not None
    ]

    for result in scored_results:
        missing_metrics = set(LEXICAL_METRIC_NAMES) - result["lexical_scores"].keys()
        if missing_metrics:
            names = ", ".join(sorted(missing_metrics))
            raise ValueError(
                f"result {result['question_id']} missing lexical metrics: {names}"
            )

    denominator = len(scored_results)
    lexical = {}
    for metric_name in LEXICAL_METRIC_NAMES:
        mean = None
        if denominator:
            mean = sum(
                result["lexical_scores"][metric_name]
                for result in scored_results
            ) / denominator
        lexical[metric_name] = {
            "mean": mean,
            "denominator": denominator,
        }

    return {
        "counts": {
            "total_eligible": len(results),
            "answerable": sum(result["answerable"] for result in results),
            "unanswerable": sum(not result["answerable"] for result in results),
            "successful_generations": sum(
                result["generation_status"] == "success" for result in results
            ),
            "failed_generations": sum(
                result["generation_status"] == "failed" for result in results
            ),
            "missing_predictions": sum(
                result["generation_status"] == "missing_prediction"
                for result in results
            ),
            "scored_answers": denominator,
        },
        "lexical": lexical,
    }


def aggregate_lexical_by(results: list[dict], field: str) -> dict:
    """Group results by one preserved field and aggregate each group."""
    grouped = {}
    for result in results:
        value = result[field]
        grouped.setdefault(value, []).append(result)
    return {
        value: aggregate_lexical_results(group)
        for value, group in grouped.items()
    }


def aggregate_manual_macro(results: list[dict]) -> dict:
    """Macro-average per-manual lexical means across scored manuals."""
    by_manual = aggregate_lexical_by(results, "doc_id")
    lexical = {}
    for metric_name in LEXICAL_METRIC_NAMES:
        manual_means = [
            aggregate["lexical"][metric_name]["mean"]
            for aggregate in by_manual.values()
            if aggregate["lexical"][metric_name]["mean"] is not None
        ]
        lexical[metric_name] = {
            "mean": (
                sum(manual_means) / len(manual_means)
                if manual_means
                else None
            ),
            "denominator": len(manual_means),
        }
    return {
        "manual_count": len(by_manual),
        "scored_manual_count": sum(
            aggregate["counts"]["scored_answers"] > 0
            for aggregate in by_manual.values()
        ),
        "lexical": lexical,
    }


def aggregate_lexical_report(results: list[dict]) -> dict:
    """Build comparison reports without mixing methods or retrieval regimes."""
    missing_ids = [
        result["question_id"]
        for result in results
        if result["generation_status"] == "missing_prediction"
    ]
    if missing_ids:
        examples = ", ".join(missing_ids[:5])
        raise ValueError(
            f"cannot build final report with {len(missing_ids)} missing predictions; "
            f"example IDs: {examples}"
        )

    experiments = {}
    for result in results:
        key = (result["method"], result["retrieval_regime"])
        experiments.setdefault(key, []).append(result)

    reports = []
    for (method, retrieval_regime), experiment_results in experiments.items():
        strict_results = [
            result
            for result in experiment_results
            if result["answerable"] and result["strict"]
        ]
        non_strict_results = [
            result
            for result in experiment_results
            if result["answerable"] and not result["strict"]
        ]
        reports.append(
            {
                "method": method,
                "retrieval_regime": retrieval_regime,
                "overall": aggregate_lexical_results(experiment_results),
                "by_strict": {
                    "strict": aggregate_lexical_results(strict_results),
                    "non_strict": aggregate_lexical_results(non_strict_results),
                },
                "by_category": aggregate_lexical_by(
                    experiment_results,
                    "category",
                ),
                "by_manual": aggregate_lexical_by(
                    experiment_results,
                    "doc_id",
                ),
                "manual_macro": aggregate_manual_macro(experiment_results),
            }
        )
    return {"experiments": reports}
