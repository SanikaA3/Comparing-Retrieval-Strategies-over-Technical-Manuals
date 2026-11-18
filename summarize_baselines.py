"""Summarize saved baseline evaluations without rerunning or inventing scores.

The four-way comparison uses only ``common`` (full-answerable, 480 questions).
The three ``primary`` reports cover 595 questions and are displayed separately.
Run from the project root: python summarize_baselines.py --run-dir results/baselines
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


CONDITIONS = {
    "b0": ("B0", "none"),
    "b1_oracle": ("B1", "oracle-document"),
    "b1_open": ("B1", "open-corpus"),
    "b2": ("B2", "oracle-context"),
}
POPULATIONS = {
    "common": ("full-answerable", 480, 480, 0),
    "primary": ("primary", 595, 510, 85),
}
REQUIRED_REPORTS = (
    "evaluation_manifest.json", "lexical_report.json", "abstention_report.json",
)
LEXICAL = ("rouge_l_f1", "token_f1", "exact_match", "contains_match")
REFUSAL = (
    "correct_abstention_rate", "answer_on_unanswerable_rate",
    "over_refusal_rate", "answer_attempt_coverage",
)
COLUMNS = [
    "condition", "method", "retrieval_regime", "population", "status",
    "expected", "target_expected", "n_success", "n_failed", "n_missing",
    "n_answerable", "n_unanswerable", "n_lexical_scored", *LEXICAL,
    *[field for name in REFUSAL for field in
      (name, name + "_numerator", name + "_denominator")],
    "judge_status", "judge_mean_score", "judge_pass_rate",
    "judge_pass_numerator", "judge_pass_denominator", "judge_pass_threshold",
    "judge_n_eligible", "judge_n_completed", "judge_completion_rate",
    "retrieval_recall_at_5", "retrieval_recall_at_10", "retrieval_mrr",
    "retrieval_n_evaluated", "retrieval_unit", "notes",
]


class SummaryError(ValueError):
    """A report is invalid or the requested official comparison is incomplete."""


def _read(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SummaryError(f"Cannot read {path}: {exc}") from exc


def _count(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SummaryError(f"{label} must be a nonnegative integer")
    return value


def _value(value, label: str):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SummaryError(f"{label} must be numeric or null")
    if not math.isfinite(value):
        raise SummaryError(f"{label} must be finite")
    return value


def _identity(report: dict, method: str, regime: str, label: str):
    if (report.get("method"), report.get("retrieval_regime")) != (method, regime):
        raise SummaryError(f"{label}: method/retrieval_regime does not match directory")


def _rate(record: dict | None, name: str, notes: list[str]):
    """Keep nulls and all denominators; never turn missing results into zero."""
    if record is None:
        notes.append(f"missing {name}")
        return None, None, None
    denominator = _count(record.get("denominator"), name + ".denominator")
    numerator = _count(record.get("numerator"), name + ".numerator")
    value = _value(record.get("value"), name)
    if numerator > denominator:
        raise SummaryError(f"{name}: numerator exceeds denominator")
    if denominator == 0 and value is not None:
        raise SummaryError(f"{name}: zero denominator must have a null value")
    if denominator and value is not None and not math.isclose(
        value, numerator / denominator, abs_tol=1e-9
    ):
        raise SummaryError(f"{name}: value disagrees with numerator/denominator")
    if denominator and value is None:
        notes.append(f"missing {name} value")
    return value, numerator, denominator


def _answer_row(folder: Path, condition: str, population: str):
    manifest = _read(folder / "evaluation_manifest.json")
    lexical = _read(folder / "lexical_report.json")
    abstention = _read(folder / "abstention_report.json")
    method, regime = CONDITIONS[condition]
    expected_population, target, target_answerable, target_unanswerable = POPULATIONS[population]
    notes = []
    for name, report in (("manifest", manifest), ("lexical", lexical), ("abstention", abstention)):
        _identity(report, method, regime, str(folder / name))
        if report.get("population") != expected_population:
            raise SummaryError(f"{folder}/{name}: expected population {expected_population!r}")

    overall = lexical["overall"]
    counts = overall["counts"]
    row = dict.fromkeys(COLUMNS)
    row.update(condition=condition, method=method, retrieval_regime=regime,
               population=population, target_expected=target, judge_status="not_run")
    pairs = {
        "expected": ("expected_predictions", "total_eligible"),
        "n_success": ("successful_generations", "successful_generations"),
        "n_failed": ("failed_generations", "failed_generations"),
        "n_missing": ("missing_predictions", "missing_predictions"),
    }
    for output, (manifest_key, count_key) in pairs.items():
        value = _count(manifest.get(manifest_key), str(folder / manifest_key))
        if counts.get(count_key) != value:
            raise SummaryError(f"{folder}: manifest and lexical counts differ for {output}")
        row[output] = value
    if row["n_success"] + row["n_failed"] + row["n_missing"] != row["expected"]:
        raise SummaryError(f"{folder}: generation status counts do not sum to expected")
    row["n_answerable"] = _count(counts.get("answerable"), "answerable")
    row["n_unanswerable"] = _count(counts.get("unanswerable"), "unanswerable")
    if row["n_answerable"] + row["n_unanswerable"] != row["expected"]:
        raise SummaryError(f"{folder}: answerability counts do not sum to expected")
    if (row["expected"], row["n_answerable"], row["n_unanswerable"]) != (
        target, target_answerable, target_unanswerable
    ):
        notes.append(f"population size differs from official {target}-question scope")
    if row["n_failed"]:
        notes.append(f"{row['n_failed']} generation failures; lexical means exclude them")
    if row["n_missing"]:
        notes.append(f"{row['n_missing']} missing predictions; metrics are provisional")
    if manifest.get("evaluation_complete") is not True:
        notes.append("evaluation manifest is incomplete")
    fingerprint = manifest.get("population_question_ids_sha256")
    if not isinstance(fingerprint, str) or len(fingerprint) != 64:
        notes.append("missing valid population ID fingerprint")
        fingerprint = None

    row["n_lexical_scored"] = _count(counts.get("scored_answers"), "scored_answers")
    if row["n_lexical_scored"] > min(row["n_answerable"], row["n_success"]):
        raise SummaryError(f"{folder}: lexical denominator exceeds successful answerable count")
    for name in LEXICAL:
        metric = overall.get("lexical", {}).get(name)
        if metric is None:
            notes.append(f"missing lexical metric {name}")
            continue
        if metric.get("denominator") != row["n_lexical_scored"]:
            raise SummaryError(f"{folder}: inconsistent lexical denominator for {name}")
        row[name] = _value(metric.get("mean"), name)
        if not row["n_lexical_scored"] and row[name] is not None:
            raise SummaryError(f"{folder}: no scored answers but {name} is non-null")
        if row["n_lexical_scored"] and row[name] is None:
            notes.append(f"missing lexical value {name}")

    refusal = abstention["primary"]
    ac = refusal["counts"]
    if (ac.get("total_questions"), ac.get("answerable_questions"), ac.get("unanswerable_questions")) != (
        row["expected"], row["n_answerable"], row["n_unanswerable"]
    ):
        raise SummaryError(f"{folder}: abstention population differs from lexical population")
    for name in REFUSAL:
        value, numerator, denominator = _rate(refusal.get("rates", {}).get(name), name, notes)
        wanted = row["n_unanswerable"] if name in REFUSAL[:2] else row["n_answerable"]
        if denominator is not None and denominator != wanted:
            raise SummaryError(f"{folder}: incorrect gold denominator for {name}")
        row.update({name: value, name + "_numerator": numerator, name + "_denominator": denominator})

    judge_path = folder / "judge_report.json"
    if judge_path.is_file():
        judge = _read(judge_path)
        if judge.get("population") != expected_population:
            raise SummaryError(f"{judge_path}: population mismatch")
        experiments = judge.get("experiments", [])
        if len(experiments) != 1:
            raise SummaryError(f"{judge_path}: expected exactly one experiment")
        experiment = experiments[0]
        _identity(experiment, method, regime, str(judge_path))
        jo = experiment["overall"]
        jc = jo["counts"]
        if jc.get("total_questions") != row["expected"]:
            raise SummaryError(f"{judge_path}: question count differs from answer report")
        eligible = _count(jc.get("eligible_judgments"), "eligible_judgments")
        completed = _count(jc.get("completed_judgments"), "completed_judgments")
        if completed > eligible or eligible > row["n_success"]:
            raise SummaryError(f"{judge_path}: inconsistent judge completion counts")
        mean_score = jo["quality"]["mean_score"]
        if mean_score.get("denominator") != completed:
            raise SummaryError(f"{judge_path}: inconsistent mean-score denominator")
        row["judge_mean_score"] = _value(mean_score.get("value"), "judge_mean_score")
        if completed and row["judge_mean_score"] is None:
            notes.append("missing judge mean-score value")
        if not completed and row["judge_mean_score"] is not None:
            raise SummaryError(f"{judge_path}: no completed judgments but mean score is non-null")
        rate, numerator, denominator = _rate(jo["quality"].get("pass_rate"), "judge_pass_rate", notes)
        if denominator != completed:
            raise SummaryError(f"{judge_path}: inconsistent pass-rate denominator")
        coverage, covered, coverage_total = _rate(
            jo.get("coverage", {}).get("completion_rate"), "judge_completion_rate", notes
        )
        if (covered, coverage_total) != (completed, eligible):
            raise SummaryError(f"{judge_path}: inconsistent completion-rate denominator")
        row.update(judge_pass_rate=rate, judge_pass_numerator=numerator,
                   judge_pass_denominator=denominator, judge_n_eligible=eligible,
                   judge_n_completed=completed, judge_completion_rate=coverage,
                   judge_pass_threshold=judge.get("pass_threshold"),
                   judge_status="complete" if completed == eligible else "incomplete")
        if completed != eligible:
            notes.append(f"judge incomplete: {completed}/{eligible} eligible judgments completed")
    elif manifest.get("judge_enabled"):
        row["judge_status"] = "missing_report"
        notes.append("judge enabled but judge_report.json missing")
    row["notes"] = "; ".join(notes)
    row["status"] = "INCOMPLETE" if notes else "COMPLETE"
    return row, fingerprint


def build_summary(run_dir: str | Path, *, allow_incomplete: bool = False) -> dict:
    """Read the seven required evaluations and attach matching retrieval scores."""
    root = Path(run_dir)
    rows, issues, sources = [], [], []
    fingerprints = {"common": set(), "primary": set()}
    for population in POPULATIONS:
        for condition in CONDITIONS:
            if population == "primary" and condition == "b2":
                continue
            folder = root / "evaluation" / condition / population
            missing = [name for name in REQUIRED_REPORTS if not (folder / name).is_file()]
            if missing:
                issues.append(f"{condition}/{population}: missing {', '.join(missing)}")
                continue
            row, fingerprint = _answer_row(folder, condition, population)
            rows.append(row)
            sources.extend(str(folder / name) for name in REQUIRED_REPORTS)
            if (folder / "judge_report.json").is_file():
                sources.append(str(folder / "judge_report.json"))
            if fingerprint:
                fingerprints[population].add(fingerprint)
            if row["status"] != "COMPLETE":
                issues.append(f"{condition}/{population}: {row['notes']}")
    for population, values in fingerprints.items():
        if len(values) > 1:
            raise SummaryError(f"{population}: conditions evaluated different question IDs")

    def retrieval_issue(regime: str, message: str):
        issues.append(message)
        for row in rows:
            if row["method"] == "B1" and row["retrieval_regime"] == regime and row["population"] == "common":
                row["status"] = "INCOMPLETE"
                row["notes"] = "; ".join(filter(None, (row["notes"], message)))

    for regime in ("oracle-document", "open-corpus"):
        path = root / "retrieval" / regime / "aggregate.json"
        if not path.is_file():
            retrieval_issue(regime, f"missing retrieval report: {path}")
            continue
        report = _read(path)
        if not isinstance(report, list):
            raise SummaryError(f"{path}: retrieval aggregate must be a list")
        matches = [entry for entry in report if entry.get("regime") == regime
                   and str(entry.get("method", "")).lower() in {"bm25", "b1"}]
        if len(matches) != 1:
            raise SummaryError(f"{path}: expected one BM25 aggregate for {regime}")
        retrieval = matches[0]
        count = _count(retrieval.get("n_evaluated"), "retrieval.n_evaluated")
        if count != 480:
            retrieval_issue(regime, f"retrieval/{regime}: expected 480 evaluated questions, found {count}")
        scores = {"retrieval_recall_at_5": retrieval.get("recall_at_5"),
                  "retrieval_recall_at_10": retrieval.get("recall_at_10"),
                  "retrieval_mrr": retrieval.get("mrr")}
        for name, value in scores.items():
            scores[name] = _value(value, name)
            if value is None:
                retrieval_issue(regime, f"retrieval/{regime}: missing {name}")
        sources.append(str(path))
        for row in rows:
            if row["method"] == "B1" and row["retrieval_regime"] == regime and row["population"] == "common":
                # Never attach 480-question retrieval scores to a different-size smoke scope.
                if row["expected"] == count == 480:
                    row.update(scores, retrieval_n_evaluated=count, retrieval_unit=retrieval.get("unit"))

    official_complete = not issues and len(rows) == 7
    summary = {
        "schema_version": "baseline-summary-v1", "run_dir": str(root),
        "official_complete": official_complete, "allow_incomplete": allow_incomplete,
        "populations": {
            "common": "480 full-scoring answerable questions; compare B0, both B1 regimes, and B2 only here",
            "primary": "595 answer-eligible questions (510 answerable, 85 unanswerable); excludes B2",
        },
        "population_question_ids_sha256": {
            key: next(iter(values)) if values else None for key, values in fingerprints.items()
        },
        "issues": issues, "rows": rows, "source_reports": sources,
        "notes": [
            "Lexical means use successful answerable generations only; failures and missing rows are not zero scores.",
            "Refusal-rate denominators are the full selected gold populations; inspect generation failures alongside rates.",
            "Null means unavailable or not applicable; zero means a reported measured zero.",
            "Judge results are optional and reported only when judge_report.json exists; no judge score is inferred.",
            "Retrieval metrics are shown only on the B1 common 480-question rows.",
        ],
    }
    if not official_complete and not allow_incomplete:
        raise SummaryError("Incomplete baseline comparison; use --allow-incomplete only for development:\n- "
                           + "\n- ".join(issues))
    return summary


def _display(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(rows: list[dict], fields: list[tuple[str, str]]) -> list[str]:
    if not rows:
        return ["No complete set of source reports is available for this population."]
    return ["| " + " | ".join(label for _, label in fields) + " |",
            "| " + " | ".join("---" for _ in fields) + " |",
            *["| " + " | ".join(_display(row[key]) for key, _ in fields) + " |" for row in rows]]


def render_markdown(summary: dict) -> str:
    ready = "COMPLETE" if summary["official_complete"] else "INCOMPLETE / DEVELOPMENT ONLY"
    lines = ["# Baseline results", "", f"**Status: {ready}**", "",
             "Populations are separated below. Do not compare primary scores with common scores.", ""]
    for population, label in (("common", "Common comparison: 480 answerable questions"),
                              ("primary", "Primary evaluation: 595 questions; B0 and B1 only")):
        rows = [row for row in summary["rows"] if row["population"] == population]
        lines.extend([f"## {label}", ""])
        lines.extend(_table(rows, [(key, label) for key, label in [
            ("condition", "Condition"), ("status", "Status"), ("expected", "Expected"),
            ("n_success", "Success"), ("n_failed", "Failed"), ("n_missing", "Missing"),
            ("n_lexical_scored", "Lexical n"), ("rouge_l_f1", "ROUGE-L F1"),
            ("token_f1", "Token F1"), ("exact_match", "Exact"), ("contains_match", "Contains"),
        ]]))
        lines.extend(["", "Refusal rates use gold-population denominators:", ""])
        lines.extend(_table(rows, [
            ("condition", "Condition"), ("correct_abstention_rate", "Correct abstention"),
            ("correct_abstention_rate_denominator", "Unanswerable n"),
            ("answer_on_unanswerable_rate", "Answer on unanswerable"),
            ("over_refusal_rate", "Over-refusal"), ("over_refusal_rate_denominator", "Answerable n"),
        ]))
        if any(row["judge_status"] != "not_run" for row in rows):
            lines.extend(["", "LLM judge:", ""])
            lines.extend(_table(rows, [
                ("condition", "Condition"), ("judge_status", "Status"),
                ("judge_mean_score", "Mean score"), ("judge_pass_rate", "Pass rate"),
                ("judge_pass_denominator", "Scored n"), ("judge_n_eligible", "Eligible n"),
                ("judge_pass_threshold", "Pass threshold"),
            ]))
        else:
            lines.extend(["", "LLM judge: no judge reports supplied."])
        lines.append("")
    retrieval_rows = [row for row in summary["rows"]
                      if row["population"] == "common" and row["method"] == "B1"]
    lines.extend(["## Retrieval: common 480-question population only", ""])
    lines.extend(_table(retrieval_rows, [
        ("condition", "Condition"), ("retrieval_n_evaluated", "Evaluated n"),
        ("retrieval_unit", "Unit"), ("retrieval_recall_at_5", "Recall@5"),
        ("retrieval_recall_at_10", "Recall@10"), ("retrieval_mrr", "MRR"),
    ]))
    lines.extend(["", "## Notes", "", *[f"- {note}" for note in summary["notes"]]])
    if summary["issues"]:
        lines.extend(["", "## Incomplete or missing work", "",
                      *[f"- {issue}" for issue in summary["issues"]]])
    return "\n".join(lines) + "\n"


def write_summary(summary: dict, run_dir: str | Path) -> None:
    root = Path(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (root / "summary.md").write_text(render_markdown(summary), encoding="utf-8")
    with (root / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(summary["rows"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="results/baselines")
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="write visibly provisional summaries for smoke/development runs")
    args = parser.parse_args(argv)
    try:
        summary = build_summary(args.run_dir, allow_incomplete=args.allow_incomplete)
        write_summary(summary, args.run_dir)
    except (SummaryError, KeyError, TypeError) as exc:
        parser.exit(2, f"Summary failed: {exc}\n")
    print(f"Wrote summary.csv, summary.md, summary.json to {args.run_dir}; "
          f"official_complete={summary['official_complete']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
