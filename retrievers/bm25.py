from collections import defaultdict
from nltk.tokenize import word_tokenize
from rank_bm25 import BM25Okapi
from corpus import Unit

def tokenize(text: str) -> list[str]:
    """match the project's lowercase NLTK tokenization convention"""
    return word_tokenize(text.lower())

class BM25Retriever:
    def __init__(self, units: list[Unit]):
        """build corpus-wide and per-manual BM25 indexes over supplied units"""
        if not units:
            raise ValueError("Cannot index an empty corpus")
        self.units = list(units)
        
        unit_ids = [u.unit_id for u in self.units]
        if len(unit_ids) != len(set(unit_ids)):
            raise ValueError("Duplicate unit IDs")
        
        tokenized_units = [tokenize(u.text) for u in self.units]
        
        self.open_index = BM25Okapi(tokenized_units)
        self.doc_positions = defaultdict(list)
        
        for position, unit in enumerate(self.units):
            self.doc_positions[unit.doc_id].append(position)
            
        self.doc_indexes = {
            doc_id: BM25Okapi(
                [tokenized_units[i] for i in positions]
            )
            for doc_id, positions in self.doc_positions.items()
        }
    def retrieve(
        self, 
        query: str,
        *,
        regime: str,
        doc_id: str | None = None,
        top_k: int | None = None
    ) -> list[Unit]:
        """return ranked units"""
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be positive")
        if regime == "open-corpus":
            positions = list(range(len(self.units)))
            index = self.open_index
        elif regime == "oracle-document":
            if doc_id not in self.doc_indexes:
                raise ValueError(f"Unknown oracle manual: {doc_id}")
            positions = self.doc_positions[doc_id]
            index = self.doc_indexes[doc_id]
        else:
            raise ValueError(f"Unknown regime: {regime}")
        scores = index.get_scores(tokenize(query))
        ranked_positions = sorted(range(len(positions)), key=lambda i : (-float(scores[i]), i),)
        if top_k is not None:
            ranked_positions = ranked_positions[:top_k]
            
        return [
            self.units[positions[i]]
            for i in ranked_positions
        ]