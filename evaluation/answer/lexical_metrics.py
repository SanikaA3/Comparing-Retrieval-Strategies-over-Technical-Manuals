"""Lexical answer metrics used by the TechManualQA benchmark."""

from rouge_score import rouge_scorer


_ROUGE_SCORER = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def _normalize(text: str) -> str:
    """Apply the benchmark authors' normalization for string comparisons."""
    return text.strip().lower()


def exact_match(reference: str, prediction: str) -> float:
    """Return 1.0 when normalized reference and prediction are identical."""
    reference_normalized = _normalize(reference)
    prediction_normalized = _normalize(prediction)
    return 1.0 if prediction_normalized == reference_normalized else 0.0


def contains_match(reference: str, prediction: str) -> float:
    """Return 1.0 when the normalized prediction contains the reference."""
    reference_normalized = _normalize(reference)
    prediction_normalized = _normalize(prediction)
    return 1.0 if reference_normalized in prediction_normalized else 0.0


def rouge_l_scores(reference: str, prediction: str) -> dict[str, float]:
    """Return ROUGE-L precision, recall, and F1 using the benchmark scorer."""
    score = _ROUGE_SCORER.score(reference, prediction)["rougeL"]
    return {
        "rouge_l_precision": score.precision,
        "rouge_l_recall": score.recall,
        "rouge_l_f1": score.fmeasure,
    }


def rouge_l_f1(reference: str, prediction: str) -> float:
    """Return only the ROUGE-L F1 score."""
    return rouge_l_scores(reference, prediction)["rouge_l_f1"]


def token_f1(reference: str, prediction: str) -> float:
    """Return the benchmark authors' set-based whitespace-token F1."""
    reference_tokens = set(_normalize(reference).split())
    prediction_tokens = set(_normalize(prediction).split())

    if not reference_tokens or not prediction_tokens:
        return 0.0

    common_tokens = reference_tokens & prediction_tokens
    precision = len(common_tokens) / len(prediction_tokens)
    recall = len(common_tokens) / len(reference_tokens)

    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
