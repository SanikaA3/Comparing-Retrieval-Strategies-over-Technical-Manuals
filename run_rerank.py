"""Rerank a first-stage ranking with a cross-encoder and evaluate M2."""

from retrievers.bm25 import BM25Retriever
from retrievers.hybrid import HybridRetriever
from retrievers.rerank import MODEL, CrossEncoderScorer, RerankRetriever
from run_dense import run_retrieval

# M1 and M1-H only: the methodology reranks the stronger of those two, and both
# need the dense index the shared runner loads. Adding a lexical-only first
# stage would mean building an index it never reads.
FIRST_STAGES = ("dense", "m1-h")


def add_args(parser):
    parser.add_argument("--first-stage", choices=FIRST_STAGES, default="m1-h",
                        help="Ranking M2 reorders (default: m1-h)")
    parser.add_argument("--pool-size", type=int, default=50,
                        help="Candidates reranked per question (default: 50)")
    parser.add_argument("--reranker", default=MODEL,
                        help=f"Cross-encoder checkpoint (default: {MODEL})")
    parser.add_argument("--reranker-revision", required=True,
                        help="Pinned cross-encoder checkpoint commit")
    parser.add_argument("--rrf-k", type=int, default=60,
                        help="RRF constant when --first-stage is m1-h (default: 60)")


def build(units, dense, args):
    """Wrap the chosen first stage in the cross-encoder reranker."""
    stages = {
        "dense": lambda: dense,
        "m1-h": lambda: HybridRetriever(BM25Retriever(units), dense, rrf_k=args.rrf_k),
    }
    scorer = CrossEncoderScorer(
        revision=args.reranker_revision, model=args.reranker, device=args.device,
        batch_size=args.batch_size, local_only=args.local_only,
    )
    return RerankRetriever(stages[args.first_stage](), scorer,
                           pool_size=args.pool_size)


def main():
    run_retrieval(method="m2", add_args=add_args, wrap=build, description=__doc__)


if __name__ == "__main__":
    main()
