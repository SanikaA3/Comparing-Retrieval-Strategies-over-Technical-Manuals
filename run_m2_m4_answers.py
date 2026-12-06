"""Generate, evaluate and report answers for M1, M1-H, M2, M3 and M4.

Each condition replays a saved retrieval run, so none of them needs a new answer
pipeline. ``run_baselines.run_experiment`` accepts
any object with the shared retrieve(query, *, regime, doc_id, top_k) contract and
``evaluate_baselines`` iterates the EXPERIMENTS registry, so the two conditions
slot in by registration. Generator, prompt, context packing, checkpointing, judge
and scoring are therefore identical to B0/B1/B2.

The first stage replays the rankings already written by ``run_rerank.py`` and
``run_m4.py`` instead of retrieving again. That keeps nothing but the generator on
the GPU -- holding an encoder and two cross-encoders there while Qwen3-8B loads is
what caused an out-of-memory failure -- and it grounds every answer in exactly the
ranking that was scored.

Every stage runs in one process because the registry is patched in memory and
``evaluate_baselines`` reads it at call time; a separate process would not see M2
and M4 at all.

Usage:
    python run_m2_m4_answers.py --stage all
    python run_m2_m4_answers.py --stage report
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UNIT = "para512"
REGIME = "open-corpus"
# Saved retrieval runs, one per condition: the label recorded in the predictions,
# and the directory to replay. All para512 open-corpus -- M3's pools are para512,
# so everything matches them and the five conditions compare to each other.
#
# M1 and M1-H are here because they are the rows M2 and M4 are measured against,
# and because answer quality is the whole point of varying retrieval; leaving
# them out would compare the reranking conditions only to the baselines.
RETRIEVAL = {
    "m1": ("M1", ROOT / "results/retrieval/m1-para512-open-corpus"),
    "m1_h": ("M1-H", ROOT / "results/retrieval/m1-h-para512-open-corpus"),
    "m2": ("M2", ROOT / "results/retrieval/m2-para512-open-corpus"),
    "m3": ("M3", ROOT / "results/retrieval/m3-partial_m3_100-hybrid"),
    "m4": ("M4", ROOT / "results/retrieval/m4-partial_m3_100-hybrid"),
}


def register():
    """Make M2 and M4 the only conditions the runner and evaluator know about.

    Leaving B0/B1/B2 in the registry would make the evaluator demand baseline
    prediction files this run directory does not hold. Both conditions are scored
    on the 480 full-answerable questions alone, like B2, because the saved
    rankings cover exactly that population and no other.
    """
    import evaluate_baselines
    import run_baselines

    conditions = {name: (label, REGIME) for name, (label, _) in RETRIEVAL.items()}
    run_baselines.EXPERIMENTS.clear()
    run_baselines.EXPERIMENTS.update(conditions)
    evaluate_baselines.COMMON_ONLY.update(conditions)
    return run_baselines


def replay(folder: Path, by_id: dict, top_k: int) -> dict[str, list[str]]:
    """A question-text to ranked-unit-id map taken from a saved retrieval run."""
    path = folder / "predictions.jsonl"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run the retrieval stage first.")
    rankings = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            question = by_id.get(row["question_id"])
            if question:
                # Only the first top_k are ever used as context.
                rankings[question["question_text"]] = row["ranked_unit_ids"][:top_k]
    return rankings


def generate(run_dir: Path):
    import corpus
    from baseline_model import QwenGenerator
    from retrievers.frozen import FrozenRanking

    run_baselines = register()
    config = json.loads((ROOT / "configs/baselines.json").read_text(encoding="utf-8"))
    config["unit"] = UNIT
    lock = json.loads((ROOT / "configs/model_lock.json").read_text(encoding="utf-8"))

    units = corpus.load_units(unit=UNIT)
    manual_names = {m["doc_id"]: m["name"]
                    for m in json.loads((ROOT / "manuals.json").read_text(encoding="utf-8"))}
    eligible = run_baselines.select_questions(corpus.load_questions(), None, config["seed"])
    by_id = {q["question_id"]: q for q in eligible}

    replays = {name: replay(folder, by_id, config["top_k"])
               for name, (_, folder) in RETRIEVAL.items()}
    covered = set.intersection(*({q["question_id"] for q in eligible
                                  if q["question_text"] in r} for r in replays.values()))
    questions = [q for q in eligible if q["question_id"] in covered]
    answerable = {q["question_id"] for q in eligible if q["scoring"] == "full" and q["answerable"]}
    if covered != answerable:
        raise SystemExit(f"Saved rankings cover {len(covered)} questions, not the "
                         f"{len(answerable)} full-answerable ones the evaluator scores")
    print(f"{len(units)} units; {len(questions)} questions ranked by every run", flush=True)

    generator = QwenGenerator(
        model_id=config["model_id"], revision=lock["revision"], device=config["device"],
        dtype=config["dtype"], max_input_tokens=config["max_input_tokens"],
        max_new_tokens=config["max_new_tokens"], seed=config["seed"], local_files_only=True)

    fingerprint = {"config": config, "model_lock": lock,
                   "project_sha256": run_baselines.project_fingerprint(),
                   "runtime_versions": run_baselines.runtime_versions(),
                   "question_ids": [q["question_id"] for q in questions],
                   "protocol": "m2-m4-v1", "smoke": False}
    run_hash = run_baselines.digest(fingerprint)
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = run_dir / "run_manifest.json"
    if not manifest.exists():
        run_baselines.atomic_json(manifest, dict(fingerprint, run_hash=run_hash))

    for name, rankings in replays.items():
        print("generating", name, flush=True)
        run_baselines.run_experiment(
            name, questions, generator, config, run_dir, run_hash, manual_names, units,
            FrozenRanking(rankings, units, regime=REGIME))


def evaluate(run_dir: Path, *, judge: bool):
    """Score the predictions, optionally with the judge, in this process."""
    register()
    import evaluate_baselines

    saved = sys.argv
    sys.argv = ["evaluate_baselines.py", "--run-dir", str(run_dir)] + (["--judge"] if judge else [])
    try:
        evaluate_baselines.main()
    finally:
        sys.argv = saved


def refusal_rule():
    """The baselines' explicit-refusal correction, from the script that defines it.

    Imported rather than reimplemented so the Pass% means the same thing it means
    for B0/B1/B2. The module is standard library only and guards its entry point.
    """
    path = ROOT / "scripts/postprocess_judge_refusals.py"
    spec = importlib.util.spec_from_file_location("judge_refusals", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.corrected_score, module.THRESHOLD


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def retrieval_recall(folder: Path, ids: set[str] | None) -> tuple[float | None, int]:
    path = folder / "per_question.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    scored = [r for r in rows if r["status"] == "evaluated"
              and (ids is None or r["question_id"] in ids)]
    return mean([r["recall_at_5"] for r in scored]), len(scored)


def answer_scores(folder: Path, ids: set[str] | None) -> dict:
    """Lexical means and corrected Pass% over the answerable rows of one report."""
    corrected_score, threshold = refusal_rule()
    path = folder / "per_question.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    kept = [r for r in rows if r["answerable"] and r["generation_status"] == "success"
            and (ids is None or r["question_id"] in ids)]
    judged = [corrected_score(r)[0] for r in kept if r["judge_evaluation"]["status"] == "complete"]
    return {
        "rouge_l": mean([r["lexical_scores"]["rouge_l_f1"] for r in kept]),
        "token_f1": mean([r["lexical_scores"]["token_f1"] for r in kept]),
        "pass_pct": None if not judged else 100 * sum(s >= threshold for s in judged) / len(judged),
        "n": len(kept), "n_judged": len(judged),
    }


def report(run_dir: Path):
    """Print the comparison-table rows, on the shared 50 sample and on all 480."""
    sample = set(json.loads((ROOT / "shared_eval50/question_ids.json").read_text(encoding="utf-8")))
    scopes = (("shared 50", sample), ("all 480", None))
    cell = lambda value, places=4: "-" if value is None else f"{value:.{places}f}"

    for label, ids in scopes:
        print(f"\n{label}")
        print(f"{'Method':<10}{'R@5':>9}{'ROUGE-L':>10}{'Token F1':>10}{'Pass %':>9}"
              f"{'n':>6}{'judged':>8}")
        print("-" * 62)
        for name, (label, folder) in RETRIEVAL.items():
            recall, n_retrieval = retrieval_recall(folder, ids)
            answers = run_dir / "evaluation" / name / "common"
            if not (answers / "per_question.jsonl").exists():
                print(f"{label:<10}{cell(recall):>9}{'-':>10}{'-':>10}{'-':>9}"
                      f"{n_retrieval:>6}{'-':>8}   <- no answer report yet")
                continue
            scores = answer_scores(answers, ids)
            print(f"{label:<10}{cell(recall):>9}{cell(scores['rouge_l']):>10}"
                  f"{cell(scores['token_f1']):>10}{cell(scores['pass_pct'], 2):>9}"
                  f"{scores['n']:>6}{scores['n_judged']:>8}")
    print("\nR@5 is page-level recall on para512 units, open-corpus.")
    print("Pass% is the refusal-corrected judge score >= 4/5; state that threshold.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "results/m2_m4")
    parser.add_argument("--stage", default="all",
                        choices=("generate", "evaluate", "judge", "report", "all"))
    args = parser.parse_args(argv)
    run_dir = args.run_dir.resolve()

    if args.stage in ("generate", "all"):
        generate(run_dir)
    if args.stage in ("evaluate", "all"):
        evaluate(run_dir, judge=False)
    if args.stage in ("judge", "all"):
        evaluate(run_dir, judge=True)
    if args.stage in ("report", "all"):
        report(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
