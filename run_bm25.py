"""Run BM25 retrieval and evaluate its ranked predictions."""

import argparse
import json
from pathlib import Path

import corpus
from evaluation.retrieval import evaluate_run, aggregate_results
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
        ranked = retriever.retrieve(
            question["question_text"],
            regime=args.regime,
            doc_id=question["doc"],
            top_k=None,
        )

        predictions.append({
            "question_id": question["question_id"],
            "method": "bm25",
            "regime": args.regime,
            "unit": args.unit,
            "ranking_complete": True,
            "ranked_unit_ids": [u.unit_id for u in ranked],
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
    output.mkdir(parents=True, exist_ok=True)

    with (output / "per_question.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Saved per-question results to {output / 'per_question.jsonl'}")

    summary = aggregate_results(rows)

    summary_path = output / "aggregate.json"
    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))
    print(f"Saved aggregate results to {summary_path}")

if __name__ == "__main__":
    main()