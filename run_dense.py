"""Build or reuse an M1 index and export evaluator-compatible rankings."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import corpus
from evaluation.retrieval import aggregate_results, evaluate_run, exclusion_reason
from retrievers.dense import BGEEncoder, DenseRetriever


def rank_question(retriever, question, *, regime, unit, top_k=None, method="dense"):
    """Rank one question and record how long the retriever took.

    The timer covers the whole first stage plus any reranking, since the cost
    comparison is about what a query costs end to end. It excludes index build
    and model load, which are paid once, and it measures one query at a time
    with no batching, which is the serving case.
    """
    started = perf_counter()
    hits = retriever.retrieve_scored(
        question["question_text"], regime=regime, doc_id=question["doc"], top_k=top_k,
    )
    elapsed_ms = (perf_counter() - started) * 1000
    return {
        "question_id": question["question_id"], "method": method,
        "regime": regime, "unit": unit, "ranking_complete": top_k is None,
        "retrieval_ms": elapsed_ms,
        "ranked_unit_ids": [chunk.unit_id for chunk, _ in hits],
        "ranked_chunks": [
            {**{k: v for k, v in asdict(chunk).items() if k != "text"},
             "rank": rank, "score": score}
            for rank, (chunk, score) in enumerate(hits, start=1)
        ],
    }

def export_run(output_dir, predictions, rows, *, metadata=None):
    """Write the rankings, the per-question rows, and the aggregate summary.

    metadata is merged into every aggregate row; it carries the hardware the
    latency was measured on, without which the numbers cannot be compared.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, records in (("predictions.jsonl", predictions), ("per_question.jsonl", rows)):
        with (output_dir / name).open("w", encoding="utf-8") as handle:
            for row in records:
                handle.write(json.dumps(row) + "\n")
    summaries = [{**summary, **(metadata or {})} for summary in aggregate_results(rows)]
    (output_dir / "aggregate.json").write_text(
        json.dumps(summaries, indent=2) + "\n", encoding="utf-8",
    )


def run_retrieval(*, method="dense", hybrid_factory=None, add_args=None,
                  wrap=None, description=None):
    parser = argparse.ArgumentParser(
        description=description or (
            __doc__ if hybrid_factory is None else
            "Fuse BM25 and BGE rankings and evaluate M1-H."
        ),
    )
    parser.add_argument("--unit", choices=("page", "para512"), default="page")
    parser.add_argument("--regime", choices=("oracle-document", "open-corpus"), required=True)
    parser.add_argument("--revision", required=True, help="Pinned BGE checkpoint commit")
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--local-only", action="store_true")
    if hybrid_factory is not None:
        parser.add_argument("--rrf-k", type=int, default=60,
                            help="Positive RRF rank constant (default: 60)")
    if add_args is not None:
        add_args(parser)
    args = parser.parse_args()
    if hybrid_factory is not None and args.rrf_k < 1:
        parser.error("--rrf-k must be positive")
    encoder = BGEEncoder(revision=args.revision, device=args.device,
                         batch_size=args.batch_size, local_only=args.local_only)
    units = corpus.load_units(unit=args.unit)
    retriever = DenseRetriever.load_or_build(args.index, units, encoder)
    if hybrid_factory is not None:
        retriever = hybrid_factory(units, retriever, rrf_k=args.rrf_k)
    if wrap is not None:
        retriever = wrap(units, retriever, args)
    predictions = [
        rank_question(retriever, q, regime=args.regime, unit=args.unit, method=method)
        for q in corpus.load_questions() if exclusion_reason(q) is None
    ]
    rows = evaluate_run(predictions, method=method, regime=args.regime, unit=args.unit)
    export_run(args.output_dir, predictions, rows, metadata={"device": args.device})


def main():
    run_retrieval()


if __name__ == "__main__":
    main()
