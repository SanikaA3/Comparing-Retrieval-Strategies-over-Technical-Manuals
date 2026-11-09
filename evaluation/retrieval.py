from collections import Counter
import corpus
import json
from pathlib import Path
from statistics import mean
from evaluation.metrics import score_ranking

VALID_REGIMES = {"oracle-document", "open-corpus"}
VALID_UNITS = {"page", "para512"}

def load_evaluation_data(unit="page"):
    """load benchmark questions and retrieval units into ID lookups"""
    if unit not in VALID_UNITS:
        raise ValueError(f"Unknown retrieval unit: {unit}")
    questions = corpus.load_questions()
    units = corpus.load_units(unit=unit)
    
    question_index = {q["question_id"]: q for q in questions}
    unit_index = {u.unit_id: u for u in units}
    
    if len(question_index) != len(questions):
        raise ValueError("Duplicate question IDs in benchmark")
    
    if len(unit_index) != len(units):
        raise ValueError("Duplicate retrieval unit IDs")
    
    return question_index, unit_index

def exclusion_reason(question):
    """return an exclusion reason, or None when retrieval scoring is valid"""
    if question["scoring"] != "full":
        return f"scoring={question['scoring']}"
    if (not question["answerable"]
       or question["gold_page"] is None 
       or question.get("category") == "Unanswerable"):
        return "no_gold_page"
    return None

def gold_pages(question):
    """return the question's gold manual/page pair, or an empty set"""
    if question["gold_page"] is None:
        return set()
    return {(question["doc"], question["gold_page"])}

def validate_prediction(prediction, question_index, unit_index):
    """validate prediction fields and IDs, then resolve ranked units"""
    required = {
        "question_id",
        "method",
        "regime",
        "unit",
        "ranking_complete",
        "ranked_unit_ids"
    }
    missing = required - prediction.keys()
    if missing:
        raise ValueError(f"Missing prediction fields: {sorted(missing)}")
    question_id = prediction["question_id"]
    if question_id not in question_index:
        raise ValueError(f"Unknown question ID: {question_id}")
    if prediction["regime"] not in VALID_REGIMES:
        raise ValueError(f"Unknown regime: {prediction['regime']}")
    if prediction["unit"] not in VALID_UNITS:
        raise ValueError(f"Unknown unit: {prediction['unit']}")
    if (not isinstance(prediction["method"], str)
        or not prediction["method"].strip()):
        raise ValueError("method must be nonempty string")
    if not isinstance(prediction["ranking_complete"], bool):
        raise ValueError("ranking_complete must be boolean")
    ranked_ids = prediction["ranked_unit_ids"]
    if not isinstance(ranked_ids, list):
        raise ValueError("ranked_unit_ids must be a list")
    if not all(isinstance(uid, str) for uid in ranked_ids):
        raise ValueError("Every ranked unit ID must be a string")
    if len(ranked_ids) != len(set(ranked_ids)):
        raise ValueError("Repeated unit IDs in prediction")
    question = question_index[question_id]
    ranked_units = []
    
    for unit_id in ranked_ids:
        if unit_id not in unit_index:
            raise ValueError(f"Unknown unit ID: {unit_id}")
        unit = unit_index[unit_id]
        
        if(prediction["regime"] == "oracle-document"
           and unit.doc_id != question["doc"]):
            raise ValueError(
                f"Oracle prediction for {question_id} contains  "
                f"a unit from another manual: {unit_id}"
            )
        ranked_units.append(unit)
    return question, ranked_units

def evaluate_run(predictions, *, method, regime, unit):
    """score one retrieval run and record excluded questions"""
    if regime not in VALID_REGIMES:
        raise ValueError(f"Unknown regime: {regime}")
    if unit not in VALID_UNITS:
        raise ValueError(f"Unknown unit: {unit}")
    
    question_index, unit_index = load_evaluation_data(unit=unit)
    prediction_index = {}
    
    for prediction in predictions: 
        expected = (method, regime, unit)
        actual = (prediction["method"], prediction["regime"], prediction["unit"])

        if actual != expected:
            raise ValueError(
                f"Prediction metadata {actual} does not match run {expected}"
            )
            
        question, ranked_units = validate_prediction(prediction, question_index, unit_index)
        question_id = question["question_id"]
        if question_id in prediction_index:
            raise ValueError(f"Duplicate prediction: {question_id}")
        if prediction["ranking_complete"]:
            candidate_ids = {
                uid 
                for uid, candidate in unit_index.items()
                if regime == "open-corpus" 
                or candidate.doc_id == question["doc"]
            }
            if set(prediction["ranked_unit_ids"]) != candidate_ids:
                raise ValueError(f"Complete ranking does not cover all candidates: "
                f"{question_id}")
        prediction_index[question_id] = (prediction, ranked_units)
    eligible_ids = {
        qid
        for qid, question in question_index.items()
        if exclusion_reason(question) is None
    }
    
    missing = eligible_ids - prediction_index.keys()
    if missing:
        raise ValueError(
            f"Missing predictions for {len(missing)} eligible questions; "
            f"examples: {sorted(missing)[:5]}"
        )
    
    rows = []
    for question_id, question in question_index.items():
        row = {
            "question_id" : question_id,
            "doc": question["doc"],
            "method": method,
            "regime": regime, 
            "unit": unit,
            "gold_pages": sorted(gold_pages(question))
        }
        reason = exclusion_reason(question)
        
        if reason is not None:
            row.update({
                "status": "skipped",
                "skip_reason": reason,
            })
        else:
            prediction, ranked_units = prediction_index[question_id]
            
            row["ranking_complete"] = prediction["ranking_complete"]
            row.update(
                score_ranking(
                    ranked_units, gold_pages(question), ranking_complete=prediction["ranking_complete"]
                )
            )
        rows.append(row)
        
    return rows

def aggregate_results(rows):
    """average metrics separately for each method/regime/unit"""
    groups = {}

    for row in rows:
        key = (row["method"], row["regime"], row["unit"])
        groups.setdefault(key, []).append(row)

    summaries = []

    for (method, regime, unit), group in sorted(groups.items()):
        evaluated = [
            row for row in group
            if row["status"] == "evaluated"
        ]
        skipped = [
            row for row in group
            if row["status"] == "skipped"
        ]

        def average(field):
            if not evaluated:
                return None

            values = [row.get(field) for row in evaluated]
            if any(value is None for value in values):
                return None

            return mean(values)

        summaries.append({
            "method": method,
            "regime": regime,
            "unit": unit,
            "n_evaluated": len(evaluated),
            "n_skipped": len(skipped),
            "skip_reasons": dict(Counter(
                row["skip_reason"] for row in skipped
            )),
            **{
                f"recall_at_{k}": average(f"recall_at_{k}")
                for k in (1, 3, 5, 10)
            },
            "mrr": average("reciprocal_rank"),
            "mrr_at_10": average("reciprocal_rank_at_10"),
        })

    return summaries
        
def main():
    """print corpus sizes and retrieval-evaluation eligiblity counts"""
    question_index, unit_index = load_evaluation_data(unit="page")
    exclusions = Counter()
    eligible_count = 0
    
    for question in question_index.values():
        reason = exclusion_reason(question)
        if reason is None:
            eligible_count += 1
        else:
            exclusions[reason] += 1
    
    print(f"Loaded questions: {len(question_index)}")
    print(f"Loaded page units: {len(unit_index)}")
    print(f"Eligible answerable questions: {eligible_count}")
    
    for reason, count in sorted(exclusions.items()):
        print(f"Excluded ({reason}): {count}")

if __name__ == "__main__":
    main()