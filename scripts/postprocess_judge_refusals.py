"""Audit a completed Task 3 run and report a narrow, post-hoc score correction.

Uses only the Python standard library. Never edits raw results or calls a model.
Run from the repository root: python scripts/postprocess_judge_refusals.py
"""

import argparse
import csv
import hashlib
import json
import math
import tempfile
import zipfile
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path


VERSION = "explicit-refusal-correction-v1"
REFUSAL = "i cannot answer this question."
THRESHOLD = 4
CONDITIONS = ("b0", "b1_oracle", "b1_open", "b2")
RULE = (
    "For a successful generation on a gold-answerable question with a completed "
    "judge score, set the derived score to 1 only when the original abstention "
    "evaluator flags is_abstention=true, ambiguous=false, and both response and "
    "scoring classifications are explicit_abstention. Keep every other score "
    "unchanged. Apply identically to all four conditions."
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(text):
    return " ".join(text.split()).lower()


def percent(numerator, denominator):
    value = Decimal(numerator) * 100 / Decimal(denominator)
    return f"{value.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}%"


def corrected_score(row):
    judge = row["judge_evaluation"]
    abstention = row["abstention_evaluation"]
    score = judge.get("score")
    match = (
        row["answerable"] is True
        and row["generation_status"] == "success"
        and judge["status"] == "complete"
        and abstention["is_abstention"] is True
        and abstention["ambiguous"] is False
        and abstention["response_classification"] == "explicit_abstention"
        and abstention["scoring_classification"] == "explicit_abstention"
    )
    return (1 if match else score), match


def load_json(path, hashes, root):
    hashes[path.relative_to(root).as_posix()] = digest(path)
    return json.loads(path.read_text(encoding="utf-8"))


def load_rows(path, hashes, root):
    hashes[path.relative_to(root).as_posix()] = digest(path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [row["question_id"] for row in rows]
    require(len(ids) == len(set(ids)), f"Duplicate question IDs: {path}")
    return rows


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path, rows):
    require(bool(rows), f"No rows to write: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, source):
    eligible = [row for row in rows if row["answerable"]]
    raw = [row["judge_evaluation"]["score"] for row in eligible]
    adjusted = [corrected_score(row)[0] for row in eligible]
    matched = [row for row in eligible if corrected_score(row)[1]]
    changed = sum(a != b for a, b in zip(raw, adjusted))
    refused = sum(row["abstention_evaluation"]["is_abstention"] for row in eligible)
    raw_mean = sum(raw) / len(raw)
    raw_pass = sum(value >= THRESHOLD for value in raw)
    require(math.isclose(raw_mean, source["judge_mean_score"], abs_tol=1e-12), "Raw mean disagrees with source summary")
    require(raw_pass == source["judge_pass_numerator"], "Raw pass count disagrees with source summary")
    require(len(raw) == source["judge_pass_denominator"], "Judge denominator disagrees with source summary")
    for metric in ("rouge_l_f1", "token_f1", "exact_match", "contains_match"):
        recomputed = sum(row["lexical_scores"][metric] for row in eligible) / len(eligible)
        require(math.isclose(recomputed, source[metric], abs_tol=1e-12), f"Lexical aggregate mismatch: {metric}")
    return {
        "condition": source["condition"],
        "population": source["population"],
        "n_questions": len(rows),
        "n_answerable_scored": len(raw),
        "n_unanswerable_excluded_from_judge": len(rows) - len(raw),
        "judge_pass_threshold": THRESHOLD,
        "rouge_l_f1": source["rouge_l_f1"],
        "token_f1": source["token_f1"],
        "exact_match": source["exact_match"],
        "contains_match": source["contains_match"],
        "raw_judge_mean_score": raw_mean,
        "corrected_judge_mean_score": sum(adjusted) / len(adjusted),
        "raw_judge_pass_n": raw_pass,
        "corrected_judge_pass_n": sum(value >= THRESHOLD for value in adjusted),
        "judge_pass_denominator": len(raw),
        "raw_judge_pass_rate": raw_pass / len(raw),
        "corrected_judge_pass_rate": sum(value >= THRESHOLD for value in adjusted) / len(adjusted),
        "detected_answerable_refusals": refused,
        "explicit_refusal_rule_matches": len(matched),
        "explicit_refusals_already_score_1": len(matched) - changed,
        "changed_score_count": changed,
        "other_detected_refusals_not_changed": refused - len(matched),
        "over_refusal_rate": source["over_refusal_rate"],
        "correct_abstention_rate": source["correct_abstention_rate"],
        "answer_on_unanswerable_rate": source["answer_on_unanswerable_rate"],
        "retrieval_recall_at_5": source["retrieval_recall_at_5"],
        "retrieval_recall_at_10": source["retrieval_recall_at_10"],
        "retrieval_mrr": source["retrieval_mrr"],
    }


def markdown_report(summaries, unique_changed):
    lines = [
        "# Refusal-corrected judge summary", "",
        "This is a post-hoc, rule-based correction, not a new model run or human grading.", "",
        RULE, "",
        "Raw results remain unchanged inside `results/raw_experiment_outputs.zip` (internal path: `results/baselines/`). The existing rubric assigns score 1 to refusal of an answerable question. Passing still means score >= 4.", "",
    ]
    for population in ("common", "primary"):
        lines += [f"## {population.capitalize()} population", "",
                  "Common compares the same 480 answerable questions across all conditions. Primary has 595 questions, with 510 answerable questions entering judge scores; B2 is absent. Never combine the two populations.", "",
                  "| Condition | Scored n | Raw mean | Corrected mean | Raw pass rate | Corrected pass rate | Changed scores |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for row in summaries:
            if row["population"] == population:
                raw_rate = percent(row['raw_judge_pass_n'], row['judge_pass_denominator'])
                adjusted_rate = percent(row['corrected_judge_pass_n'], row['judge_pass_denominator'])
                lines.append(f"| {row['condition']} | {row['n_answerable_scored']} | {row['raw_judge_mean_score']:.4f} | {row['corrected_judge_mean_score']:.4f} | {raw_rate} | {adjusted_rate} | {row['changed_score_count']} |")
        lines.append("")
    lines += ["## Scope and audit", "",
              f"- {unique_changed} unique (condition, question_id) scores changed; overlapping common/primary rows are counted once here.",
              "- Generated answers, retrieval results, lexical metrics, abstention labels, and raw judge rationales are not edited.",
              "- Missing/failed judgments are not assigned replacement scores; this script requires completed evaluation inputs.",
              "- Unanswerable questions remain excluded from judge means and pass rates. Their abstention metrics are unchanged.",
              "- Ambiguous or mixed answer/refusal classifications are not corrected. Original abstention classifications are preserved.",
              "- The audit manifest separately records detected refusals whose text is not exactly 'I cannot answer this question.' for inspection against the reference answer.",
              "- Other judge errors may remain. The same Qwen3-8B model generates and judges answers; these scores are not independent human accuracy.",
              "- The source README calls the rubric and pass threshold provisional and requests team approval before final reporting. This correction is documented for team review, not presented as an approved new standard.", "",
              "`per_question_scores.csv` retains raw and corrected scores for every population row. `changed_scores.csv` lists unique changes, the original judge rationale, and the correction reason. `audit_manifest.json` records source hashes and validation checks.", ""]
    return "\n".join(lines)


def run(root, out):
    require(root.is_dir(), f"Missing input directory: {root}")
    require(out != root and not out.is_relative_to(root) and not root.is_relative_to(out), "Output must be separate from the raw run directory")
    hashes = {}
    source_summary = load_json(root / "summary.json", hashes, root)
    require(source_summary["official_complete"] is True and not source_summary["issues"], "Source summary is incomplete")
    source_map = {(row["condition"], row["population"]): row for row in source_summary["rows"]}
    expected_keys = {(c, p) for c in CONDITIONS for p in (("common",) if c == "b2" else ("common", "primary"))}
    require(set(source_map) == expected_keys, "Unexpected condition/population set")
    sets = {}
    per_question = []
    summaries = []
    changes = {}
    review = {}
    generation_total = 0
    for condition in CONDITIONS:
        predictions = load_rows(root / "predictions" / f"{condition}.jsonl", hashes, root)
        expected_n = 480 if condition == "b2" else 595
        require(len(predictions) == expected_n, f"Wrong prediction count: {condition}")
        require(all(r["generation_status"] == "success" and r["generated_answer"].strip() for r in predictions), f"Failed or empty prediction: {condition}")
        pred_map = {r["question_id"]: r for r in predictions}
        generation_total += len(predictions)
        for population in (("common",) if condition == "b2" else ("common", "primary")):
            directory = root / "evaluation" / condition / population
            source = source_map[condition, population]
            require(source["judge_pass_threshold"] == THRESHOLD, "Unexpected source pass threshold")
            manifest = load_json(directory / "evaluation_manifest.json", hashes, root)
            require(manifest["evaluation_complete"] and manifest["judge_evaluation_complete"], f"Incomplete evaluation: {condition}/{population}")
            rows = load_rows(directory / "per_question.jsonl", hashes, root)
            require(len(rows) == (480 if population == "common" else 595), "Wrong population size")
            require(sum(r["answerable"] for r in rows) == (480 if population == "common" else 510), "Wrong answerable count")
            sets[condition, population] = {r["question_id"]: r for r in rows}
            for row in rows:
                question_id = row["question_id"]
                require(row["generated_answer"] == pred_map[question_id]["generated_answer"], f"Answer differs from prediction: {condition}/{question_id}")
                require(row["generation_status"] == "success", "Generation failed in evaluation record")
                judge = row["judge_evaluation"]
                old = judge.get("score")
                if row["answerable"]:
                    require(judge["status"] == "complete" and type(old) is int and 1 <= old <= 5, "Invalid or incomplete eligible judgment")
                else:
                    require(judge["status"] == "skipped_unanswerable" and old is None, "Unanswerable row entered judge denominator")
                new, match = corrected_score(row)
                changed = new != old
                per_question.append({
                    "condition": condition, "population": population, "question_id": question_id,
                    "answerable": row["answerable"], "judge_status": judge["status"],
                    "raw_judge_score": old, "corrected_judge_score": new,
                    "raw_pass": "" if old is None else old >= THRESHOLD,
                    "corrected_pass": "" if new is None else new >= THRESHOLD,
                    "explicit_refusal_rule_match": match, "score_changed": changed,
                })
                key = (condition, question_id)
                if changed:
                    item = {"condition": condition, "question_id": question_id, "populations": population,
                            "question_text": row["question_text"], "reference_answer": row["reference_answer"],
                            "generated_answer": row["generated_answer"], "raw_judge_score": old,
                            "corrected_judge_score": new, "raw_judge_rationale": judge["rationale"],
                            "correction_reason": "Unambiguous explicit refusal on a gold-answerable question; existing rubric assigns 1."}
                    if key in changes:
                        require(changes[key]["raw_judge_score"] == old, "Inconsistent duplicate raw score")
                        changes[key]["populations"] += ";" + population
                    else:
                        changes[key] = item
                if row["answerable"] and row["abstention_evaluation"]["is_abstention"] and normalize(row["generated_answer"]) != REFUSAL:
                    review[key] = {"condition": condition, "question_id": question_id,
                                   "generated_answer": row["generated_answer"], "reference_answer": row["reference_answer"],
                                   "raw_judge_score": old, "corrected_judge_score": new,
                                   "rule_matched": match,
                                   "original_abstention_evaluation": row["abstention_evaluation"]}
            summaries.append(summarize(rows, source))
    common_ids = set(sets["b0", "common"])
    for condition in CONDITIONS:
        require(set(sets[condition, "common"]) == common_ids, "Common question sets differ")
        if condition != "b2":
            primary = sets[condition, "primary"]
            require(set(primary) == set(sets["b0", "primary"]), "Primary question sets differ")
            for question_id, row in sets[condition, "common"].items():
                other = primary[question_id]
                require(row["generated_answer"] == other["generated_answer"] and row["judge_evaluation"] == other["judge_evaluation"], "Common/primary source records disagree")
                require(corrected_score(row) == corrected_score(other), "Inconsistent population correction")
    require(all(digest(root / name) == value for name, value in hashes.items()), "Raw input changed while processing")
    summaries.sort(key=lambda row: (0 if row["population"] == "common" else 1, CONDITIONS.index(row["condition"])))
    per_question.sort(key=lambda row: (row["population"], row["condition"], row["question_id"]))
    changed_rows = [changes[key] for key in sorted(changes)]
    unique_scores = [row for row in per_question if row["population"] == "primary" or row["condition"] == "b2"]
    counts = {"generated_answers": generation_total,
              "unique_completed_judgments": sum(row["judge_status"] == "complete" for row in unique_scores),
              "unique_explicit_refusal_matches": sum(row["explicit_refusal_rule_match"] for row in unique_scores),
              "unique_changed_scores": len(changed_rows),
              "unique_noncanonical_refusals_documented": len(review)}
    audit = {"schema_version": VERSION, "correction_type": "post_hoc_rule_based",
             "rule": RULE, "pass_threshold": THRESHOLD, "raw_inputs_modified": False,
             "model_inference_performed": False, "team_approval_claimed": False,
             "script_sha256": digest(Path(__file__).resolve()),
             "source_sha256": hashes, "counts": counts,
             "noncanonical_refusals_for_review": list(review.values()),
             "checks_passed": ["All generation and judge evaluations complete", "No duplicate question IDs",
                               "Evaluation answers equal original predictions", "Same common questions across conditions",
                               "Common/primary shared answers and scores agree", "Raw judge and lexical aggregates match original summary",
                               "Unanswerable questions excluded from judge denominators", "Raw input hashes unchanged"]}
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "summary.csv", summaries)
    write_json(out / "summary.json", {"schema_version": VERSION, "rule": RULE, "counts": counts, "rows": summaries})
    write_csv(out / "per_question_scores.csv", per_question)
    if changed_rows:
        write_csv(out / "changed_scores.csv", changed_rows)
    else:
        (out / "changed_scores.csv").write_text("condition,question_id,raw_judge_score,corrected_judge_score\n", encoding="utf-8")
    write_json(out / "audit_manifest.json", audit)
    (out / "summary.md").write_text(markdown_report(summaries, len(changed_rows)), encoding="utf-8")
    print(json.dumps(counts, indent=2))
    print(f"Wrote derived results to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("results/baselines"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/judge_refusal_correction"))
    parser.add_argument("--raw-archive", type=Path, default=Path("results/raw_experiment_outputs.zip"))
    args = parser.parse_args()
    if args.run_dir.is_dir():
        run(args.run_dir.resolve(), args.output_dir.resolve())
    else:
        require(args.run_dir == Path("results/baselines"), "Custom run directory does not exist")
        require(args.raw_archive.is_file(), f"Missing run directory and raw archive: {args.raw_archive}")
        checksum_file = args.raw_archive.with_suffix(".sha256")
        require(checksum_file.is_file(), "Raw archive checksum file is missing")
        expected_hash = checksum_file.read_text(encoding="utf-8").split()[0]
        require(digest(args.raw_archive) == expected_hash, "Raw archive checksum mismatch")
        temporary_parent = args.output_dir.resolve().parent
        temporary_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".baseline_raw_", dir=temporary_parent) as temporary:
            destination = Path(temporary).resolve()
            require(destination.is_relative_to(temporary_parent), "Temporary directory escaped the intended output parent")
            with zipfile.ZipFile(args.raw_archive) as archive:
                for member in archive.infolist():
                    target = (destination / member.filename).resolve()
                    require(target.is_relative_to(destination), "Unsafe archive member path")
                    if member.is_dir():
                        target.mkdir(parents=True, exist_ok=True)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(archive.read(member))
            run(destination / "results/baselines", args.output_dir.resolve())
