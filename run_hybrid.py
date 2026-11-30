"""Run and evaluate M1-H, the BM25 and BGE Reciprocal Rank Fusion retriever."""

from run_dense import run_retrieval
from retrievers.bm25 import BM25Retriever
from retrievers.hybrid import HybridRetriever


def build_hybrid(units, dense, *, rrf_k):
    return HybridRetriever(BM25Retriever(units), dense, rrf_k=rrf_k)


def main():
    run_retrieval(method="m1-h", hybrid_factory=build_hybrid)


if __name__ == "__main__":
    main()
