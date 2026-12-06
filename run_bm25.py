"""Run BM25 retrieval and evaluate its ranked predictions."""

import argparse
from pathlib import Path
from time import perf_counter

import corpus
from evaluation.retrieval import evaluate_run
from run_dense import export_run
from retrievers.bm25 import BM25Retriever


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--unit",
        choices=("page", "para512"),
        default="page",
    )
    parser.add_argument(
        "--regime",
        choices=("oracle-document", "open-corpus"),
        default="oracle-document",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
    )
    args = parser.parse_args()

    units = corpus.load_units(unit=args.unit)
    retriever = BM25Retriever(units)

    questions = [
        q
        for q in corpus.load_questions()
        if q["scoring"] == "full"
        and q["answerable"]
        and q.get("category") != "Unanswerable"
    ]

    predictions = []

    for number, question in enumerate(questions, start=1):
        started = perf_counter()
        ranked = retriever.retrieve(
            question["question_text"],
            regime=args.regime,
            doc_id=question["doc"],
            top_k=None,
        )
        elapsed_ms = (perf_counter() - started) * 1000

        predictions.append({
            "question_id": question["question_id"],
            "method": "bm25",
            "regime": args.regime,
            "unit": args.unit,
            "ranking_complete": True,
            "retrieval_ms": elapsed_ms,
            "ranked_unit_ids": [u.unit_id for u in ranked],
            # BM25 ranks units, not scored hits, so the per-chunk detail the other
            # runners export is reconstructed here from the same unit order.
            "ranked_chunks": [
                {"unit_id": u.unit_id, "doc_id": u.doc_id, "page_num": u.page_num,
                 "extraction": u.extraction, "rank": rank, "score": None}
                for rank, u in enumerate(ranked, start=1)
            ],
        })

        if number % 50 == 0 or number == len(questions):
            print(f"Retrieved {number}/{len(questions)} questions")

    rows = evaluate_run(
        predictions,
        method="bm25",
        regime=args.regime,
        unit=args.unit,
    )

    # Catch an incorrect `return row` in evaluate_run().
    if not isinstance(rows, list):
        raise TypeError("evaluate_run() must return rows, a list")

    output = Path(
        args.output_dir
        or f"results/retrieval/bm25_{args.regime}_{args.unit}"
    )
    export_run(output, predictions, rows, metadata={"device": "cpu"})
    print(f"Saved rankings, per-question rows and aggregate to {output}")
    print((output / "aggregate.json").read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()