"""Fuse BM25 and dense rankings with equal-weight Reciprocal Rank Fusion."""

from corpus import Unit


class HybridRetriever:
    def __init__(self, bm25, dense, *, rrf_k: int = 60):
        if type(rrf_k) is not int or rrf_k < 1:
            raise ValueError("rrf_k must be a positive integer")
        if tuple(bm25.units) != tuple(dense.units):
            raise ValueError("BM25 and dense indexes must use the same ordered corpus")
        self.bm25 = bm25
        self.dense = dense
        self.rrf_k = rrf_k
        self.positions = {unit.unit_id: i for i, unit in enumerate(bm25.units)}

    def retrieve_scored(
        self, query: str, *, regime: str, doc_id: str | None = None,
        top_k: int | None = None,
    ) -> list[tuple[Unit, float]]:
        """Fuse complete unit rankings before applying any output limit."""
        if top_k is not None and (type(top_k) is not int or top_k < 1):
            raise ValueError("top_k must be a positive integer")
        bm25_hits = self.bm25.retrieve(query, regime=regime, doc_id=doc_id)
        dense_hits = self.dense.retrieve(query, regime=regime, doc_id=doc_id)
        scores = {}
        for ranking in (bm25_hits, dense_hits):
            for rank, unit in enumerate(ranking, start=1):
                scores[unit] = scores.get(unit, 0.0) + 1 / (self.rrf_k + rank)
        ordered = sorted(scores, key=lambda unit: (-scores[unit], self.positions[unit.unit_id]))
        return [(unit, scores[unit]) for unit in ordered[:top_k]]

    def retrieve(self, query, *, regime, doc_id=None, top_k=None) -> list[Unit]:
        return [
            unit for unit, _ in self.retrieve_scored(
                query, regime=regime, doc_id=doc_id, top_k=top_k,
            )
        ]
