"""Export M3's saved contextual candidates as an evaluator-compatible run.

M3's pilot published its candidate pools, not an evaluator run directory, so M3
has no predictions.jsonl -- which is what the answer driver replays and what the
twin-manual analysis reads. This writes one, with no model and no GPU: the saved
order is exported unchanged, so the scores it produces are M3's own.

That makes M3 directly comparable to M1, M1-H, M2 and M4, all of which are read
from a run directory, and it is the control M4 is measured against: M4 reranks
exactly the pool this exports.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import corpus
from evaluation.retrieval import evaluate_run, exclusion_reason
from retrievers.frozen import FrozenRanking
from run_dense import rank_question
from run_m4 import export_run, load_candidates, load_replay_units

SOURCE_METHOD = "partial_m3_100-hybrid"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True,
                        help="M3's top50_candidates.jsonl[.gz]")
    parser.add_argument("--source-method", default=SOURCE_METHOD,
                        help=f"M3 condition to export (default: {SOURCE_METHOD})")
    parser.add_argument("--method", default="m3",
                        help="Condition name recorded in the output (default: m3)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--units-file", type=Path, help="Frozen source unit JSONL for candidate replay")
    args = parser.parse_args(argv)

    rankings, regime, unit, depth = load_candidates(args.candidates, args.source_method)
    questions = [q for q in corpus.load_questions() if exclusion_reason(q) is None]
    by_id = {q["question_id"]: q for q in questions}
    if rankings.keys() != by_id.keys():
        raise ValueError("Saved candidates must cover exactly the retrieval-eligible questions")

    retriever = FrozenRanking(
        {by_id[qid]["question_text"]: ids for qid, ids in rankings.items()},
        load_replay_units(unit, args.units_file), regime=regime,
    )
    # The pool is not a complete ranking, so cap at its depth and let the
    # evaluator record the run as incomplete, exactly as M4's export does.
    predictions = [
        rank_question(retriever, q, regime=regime, unit=unit, top_k=depth,
                      method=args.method)
        for q in questions
    ]
    export_run(args.output_dir, predictions,
               evaluate_run(predictions, method=args.method, regime=regime, unit=unit))
    print(f"Exported {len(predictions)} rankings for {args.method} to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
