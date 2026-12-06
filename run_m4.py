"""Rerank M3's saved contextual candidates with a cross-encoder and evaluate M4."""

import argparse
import gzip
import json
from pathlib import Path

import corpus
from evaluation.retrieval import evaluate_run, exclusion_reason
from retrievers.frozen import FrozenRanking
from retrievers.rerank import MODEL, CrossEncoderScorer, RerankRetriever
from run_dense import export_run, rank_question

SOURCE_METHOD = "partial_m3_100-hybrid"


def load_candidates(path, source_method):
    """One M3 condition's saved rankings, with the run settings they imply."""
    opener = gzip.open if path.suffix == ".gz" else open
    rankings, regimes, units, depths = {}, set(), set(), set()
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["method"] != source_method:
                continue
            rankings[row["question_id"]] = row["ranked_unit_ids"]
            regimes.add(row["regime"])
            units.add(row["unit"])
            depths.add(len(row["ranked_unit_ids"]))
    if not rankings:
        raise ValueError(f"No records with method {source_method!r} in {path}")
    for name, values in (("regime", regimes), ("unit", units), ("depth", depths)):
        if len(values) != 1:
            raise ValueError(f"Saved records disagree on {name}: {sorted(values)}")
    return rankings, regimes.pop(), units.pop(), depths.pop()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True,
                        help="M3's top50_candidates.jsonl[.gz]")
    parser.add_argument("--source-method", default=SOURCE_METHOD,
                        help=f"M3 condition to rerank (default: {SOURCE_METHOD})")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pool-size", type=int, default=50,
                        help="Candidates given cross-encoder scores (default: 50)")
    parser.add_argument("--reranker", default=MODEL,
                        help=f"Cross-encoder checkpoint (default: {MODEL})")
    parser.add_argument("--reranker-revision", required=True,
                        help="Pinned cross-encoder checkpoint commit")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--local-only", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    rankings, regime, unit, depth = load_candidates(args.candidates, args.source_method)
    questions = [q for q in corpus.load_questions() if exclusion_reason(q) is None]
    by_id = {q["question_id"]: q for q in questions}
    extra = sorted(set(rankings) - by_id.keys())
    if extra:
        raise ValueError(f"Saved rankings cover questions the evaluator excludes: {extra[:3]}")

    first_stage = FrozenRanking(
        {by_id[qid]["question_text"]: ids for qid, ids in rankings.items()},
        corpus.load_units(unit=unit), regime=regime,
    )
    scorer = CrossEncoderScorer(
        revision=args.reranker_revision, model=args.reranker, device=args.device,
        batch_size=args.batch_size, local_only=args.local_only,
    )
    retriever = RerankRetriever(first_stage, scorer, pool_size=args.pool_size)
    # The saved pool is not a complete ranking, so cap output at its depth and
    # let the evaluator record the run as incomplete.
    predictions = [
        rank_question(retriever, q, regime=regime, unit=unit, top_k=depth, method="m4")
        for q in questions
    ]
    export_run(args.output_dir, predictions,
               evaluate_run(predictions, method="m4", regime=regime, unit=unit),
               # M4's first stage is replayed from disk, so the measured latency is
               # the reranking only and understates the true per-query cost by
               # whatever M3's retrieval costs. Recorded so the gap is not hidden.
               metadata={"device": args.device,
                         "latency_excludes": "replayed first stage",
                         "source_method": args.source_method})


if __name__ == "__main__":
    main()
