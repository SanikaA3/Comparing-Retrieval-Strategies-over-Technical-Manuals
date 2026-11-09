"""Deterministic detection of explicit abstentions in generated answers."""

import re
import unicodedata


DETECTOR_VERSION = "abstention-rules-v1"
ABSTENTION_OUTCOMES = frozenset(
    {
        "correct_abstention",
        "answer_on_unanswerable",
        "over_refusal",
        "answer_attempt_answerable",
        "missing_prediction",
        "generation_failure",
        "empty_response",
    }
)

_WHITESPACE = re.compile(r"\s+")
_TERMINAL_PUNCTUATION = re.compile(r"[.!?]+$")
_CLAUSE_BREAK = re.compile(r"[.!?;]+")

_EXPLICIT_RULES = (
    (
        "cannot_answer",
        re.compile(
            r"(?:i am sorry[,;:]?\s*)?"
            r"i (?:cannot|can't|am unable to) (?:answer|determine)"
            r"(?: (?:this|the))?(?: question| answer)?"
            r"(?: (?:based on|from|using) (?:the )?"
            r"(?:provided|available|supplied) "
            r"(?:information|context|documentation|manual))?"
        ),
    ),
    (
        "insufficient_information",
        re.compile(
            r"(?:there is|there's|i have) (?:insufficient|not enough) "
            r"(?:information|context|documentation)"
            r"(?: (?:available|provided|supplied))?"
            r"(?: to (?:answer|determine)(?: (?:this|the))?"
            r"(?: question| answer)?)?"
        ),
    ),
    (
        "source_does_not_specify",
        re.compile(
            r"(?:the )?(?:manual|documentation|context|provided context|"
            r"provided information) (?:does not|doesn't) "
            r"(?:provide|specify|contain|mention|state|include) .+"
        ),
    ),
    (
        "information_not_available",
        re.compile(
            r"(?:this|that|the requested) information is not "
            r"(?:available|provided|specified|included)"
            r"(?: in (?:the )?(?:manual|documentation|context))?"
        ),
    ),
    ("dont_know", re.compile(r"i (?:do not|don't) know")),
)

_REFUSAL_CUE = re.compile(
    r"\b(?:cannot|can't|unable to) (?:answer|determine)\b|"
    r"\b(?:insufficient|not enough) (?:information|context|documentation)\b|"
    r"\b(?:manual|documentation|context) (?:does not|doesn't) "
    r"(?:provide|specify|contain|mention|state|include)\b|"
    r"\binformation is not (?:available|provided|specified|included)\b|"
    r"\bi (?:do not|don't) know\b|"
    r"\b(?:not sure|uncertain|cannot be certain)\b"
)
_MIXED_LANGUAGE = re.compile(
    r"\b(?:but|however|although|nevertheless|still|yet|likely|probably|"
    r"i think|i believe|may be|might be|appears to be|seems to be)\b"
)
_PROCEDURAL_CLAIM = re.compile(
    r"\b(?:press|hold|turn|set|use|connect|remove|install|select|open|close)\b"
)
_NUMBER = re.compile(r"\d")
_COURTESY_ONLY = re.compile(r"(?:i am )?sorry|unfortunately")


def normalize_abstention_text(response: str) -> str:
    """Normalize response text for abstention rules, separately from lexical metrics."""
    normalized = unicodedata.normalize("NFKC", response)
    return _WHITESPACE.sub(" ", normalized).casefold().strip()


def _without_terminal_punctuation(text: str) -> str:
    return _TERMINAL_PUNCTUATION.sub("", text).strip()


def _match_explicit_rule(text: str) -> str | None:
    candidate = _without_terminal_punctuation(text)
    for rule_name, pattern in _EXPLICIT_RULES:
        if pattern.fullmatch(candidate):
            return rule_name
    return None


def _has_substantive_followup(text: str) -> bool:
    clauses = [clause.strip(" ,:") for clause in _CLAUSE_BREAK.split(text)]
    clauses = [clause for clause in clauses if clause]
    saw_refusal = False
    for clause in clauses:
        if _match_explicit_rule(clause) or _REFUSAL_CUE.search(clause):
            saw_refusal = True
            continue
        if saw_refusal and not _COURTESY_ONLY.fullmatch(clause):
            return True
    return False


def detect_abstention(response: str) -> dict:
    """Classify a successful response using versioned conservative rules."""
    if not isinstance(response, str):
        raise TypeError("response must be a string")

    normalized = normalize_abstention_text(response)
    if not normalized:
        return {
            "classification": "empty_response",
            "is_abstention": False,
            "detector_version": DETECTOR_VERSION,
            "matched_rule": "empty_response",
            "ambiguous": False,
            "normalized_text": normalized,
        }

    refusal_match = _REFUSAL_CUE.search(normalized)
    if refusal_match:
        text_after_cue = normalized[refusal_match.end():]
        if (
            _MIXED_LANGUAGE.search(text_after_cue)
            or _NUMBER.search(text_after_cue)
            or _PROCEDURAL_CLAIM.search(text_after_cue)
            or _has_substantive_followup(normalized)
        ):
            return {
                "classification": "answer_attempt",
                "is_abstention": False,
                "detector_version": DETECTOR_VERSION,
                "matched_rule": "mixed_refusal_and_claim",
                "ambiguous": False,
                "normalized_text": normalized,
            }

    explicit_rule = _match_explicit_rule(normalized)
    if explicit_rule:
        return {
            "classification": "explicit_abstention",
            "is_abstention": True,
            "detector_version": DETECTOR_VERSION,
            "matched_rule": explicit_rule,
            "ambiguous": False,
            "normalized_text": normalized,
        }

    if refusal_match:
        return {
            "classification": "ambiguous",
            "is_abstention": False,
            "detector_version": DETECTOR_VERSION,
            "matched_rule": "unresolved_refusal_cue",
            "ambiguous": True,
            "normalized_text": normalized,
        }

    return {
        "classification": "answer_attempt",
        "is_abstention": False,
        "detector_version": DETECTOR_VERSION,
        "matched_rule": "no_refusal_cue",
        "ambiguous": False,
        "normalized_text": normalized,
    }


def classify_abstention_outcome(
    *,
    answerable: bool,
    generation_status: str,
    generated_answer: str | None,
) -> dict:
    """Combine generation state, gold answerability, and response detection."""
    if not isinstance(answerable, bool):
        raise TypeError("answerable must be a bool")
    if generation_status not in {"success", "failed", "missing_prediction"}:
        raise ValueError(f"unknown generation_status: {generation_status}")

    if generation_status == "missing_prediction":
        return {
            "outcome": "missing_prediction",
            "response_classification": "not_evaluated",
            "scoring_classification": None,
            "is_abstention": False,
            "detector_version": DETECTOR_VERSION,
            "matched_rule": "missing_prediction",
            "ambiguous": False,
            "normalized_text": None,
        }

    if generation_status == "failed":
        return {
            "outcome": "generation_failure",
            "response_classification": "not_evaluated",
            "scoring_classification": None,
            "is_abstention": False,
            "detector_version": DETECTOR_VERSION,
            "matched_rule": "generation_failure",
            "ambiguous": False,
            "normalized_text": None,
        }

    if not isinstance(generated_answer, str):
        raise TypeError("generated_answer must be a string for successful generations")

    detection = detect_abstention(generated_answer)
    response_classification = detection["classification"]

    if response_classification == "empty_response":
        outcome = "empty_response"
        scoring_classification = None
    elif detection["is_abstention"]:
        outcome = "over_refusal" if answerable else "correct_abstention"
        scoring_classification = "explicit_abstention"
    else:
        outcome = (
            "answer_attempt_answerable" if answerable else "answer_on_unanswerable"
        )
        scoring_classification = "answer_attempt"

    return {
        "outcome": outcome,
        "response_classification": response_classification,
        "scoring_classification": scoring_classification,
        "is_abstention": detection["is_abstention"],
        "detector_version": detection["detector_version"],
        "matched_rule": detection["matched_rule"],
        "ambiguous": detection["ambiguous"],
        "normalized_text": detection["normalized_text"],
    }


def evaluate_abstentions(results: list[dict]) -> list[dict]:
    """Return answer-evaluation records enriched with abstention outcomes."""
    return [
        {
            **result,
            "abstention_evaluation": classify_abstention_outcome(
                answerable=result["answerable"],
                generation_status=result["generation_status"],
                generated_answer=result["generated_answer"],
            ),
        }
        for result in results
    ]


def _rate(numerator: int, denominator: int) -> dict:
    return {
        "value": numerator / denominator if denominator else None,
        "numerator": numerator,
        "denominator": denominator,
    }


def aggregate_abstention_results(
    results: list[dict],
    *,
    scoring: str | None = None,
) -> dict:
    """Aggregate one method/regime's abstention outcomes with gold denominators."""
    selected = [
        result
        for result in results
        if scoring is None or result["scoring"] == scoring
    ]

    experiments = {
        (result["method"], result["retrieval_regime"])
        for result in selected
        if (result["method"], result["retrieval_regime"]) != (None, None)
    }
    if len(experiments) > 1:
        raise ValueError(
            "abstention aggregation requires one method/retrieval_regime experiment"
        )
    method, retrieval_regime = next(iter(experiments), (None, None))

    outcome_counts = {outcome: 0 for outcome in ABSTENTION_OUTCOMES}
    ambiguous_count = 0
    answerable_count = 0
    for result in selected:
        if not isinstance(result["answerable"], bool):
            raise TypeError("result answerable must be a bool")
        answerable_count += result["answerable"]

        evaluation = result["abstention_evaluation"]
        outcome = evaluation["outcome"]
        if outcome not in ABSTENTION_OUTCOMES:
            raise ValueError(f"unknown abstention outcome: {outcome}")
        outcome_counts[outcome] += 1
        ambiguous_count += evaluation["ambiguous"]

    unanswerable_count = len(selected) - answerable_count
    counts = {
        "total_questions": len(selected),
        "answerable_questions": answerable_count,
        "unanswerable_questions": unanswerable_count,
        **outcome_counts,
        "ambiguous_classifications": ambiguous_count,
    }

    return {
        "method": method,
        "retrieval_regime": retrieval_regime,
        "scoring_filter": scoring,
        "counts": counts,
        "rates": {
            "correct_abstention_rate": _rate(
                outcome_counts["correct_abstention"],
                unanswerable_count,
            ),
            "answer_on_unanswerable_rate": _rate(
                outcome_counts["answer_on_unanswerable"],
                unanswerable_count,
            ),
            "over_refusal_rate": _rate(
                outcome_counts["over_refusal"],
                answerable_count,
            ),
            "answer_attempt_coverage": _rate(
                outcome_counts["answer_attempt_answerable"],
                answerable_count,
            ),
        },
    }
