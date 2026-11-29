"""Exact cosine retrieval over reusable BGE embeddings."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np

from corpus import TOKENIZER, TARGET_TOKENS, Unit


class BGEEncoder:
    """BGE CLS embeddings with a query-only retrieval instruction."""

    instruction = "Represent this sentence for searching relevant passages: "

    def __init__(self, *, revision, device="cpu", batch_size=16, local_only=False):
        if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
            raise ValueError("revision must be a 40-character checkpoint commit hash")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.settings = {
            "model": TOKENIZER, "revision": revision, "pooling": "cls",
            "query_prefix": self.instruction, "max_length": TARGET_TOKENS,
        }
        self.device = device
        self.batch_size = batch_size
        self.local_only = local_only
        self.model = None

    def encode(self, texts, *, query=False):
        import torch
        from transformers import AutoModel, AutoTokenizer

        if self.model is None:
            options = dict(revision=self.settings["revision"],
                           local_files_only=self.local_only)
            self.tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, **options)
            self.model = AutoModel.from_pretrained(TOKENIZER, **options).to(self.device).eval()
        batches = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            if query:
                batch = [self.instruction + text for text in batch]
            inputs = self.tokenizer(
                batch, padding=True, truncation=True,
                max_length=TARGET_TOKENS, return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                vectors = self.model(**inputs).last_hidden_state[:, 0]
            batches.append(vectors.float().cpu().numpy())
        return np.concatenate(batches)


def _normalize(vectors, count):
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != count or not vectors.shape[1]:
        raise ValueError("Invalid embedding shape")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Embeddings must have finite nonzero norms")
    return vectors / norms


class DenseRetriever:
    def __init__(self, units, vectors, encoder):
        self.units = tuple(units)
        if not self.units or len({u.unit_id for u in self.units}) != len(self.units):
            raise ValueError("Expected a nonempty corpus with unique unit IDs")
        self.encoder = encoder
        self.vectors = _normalize(vectors, len(self.units))
        positions = {}
        for i, unit in enumerate(self.units):
            positions.setdefault(unit.doc_id, []).append(i)
        self.doc_positions = {doc: np.asarray(rows) for doc, rows in positions.items()}

    @classmethod
    def load_or_build(cls, path, units, encoder):
        """Reuse only indexes matching the ordered corpus and encoder settings."""
        path = Path(path)
        units = list(units)
        if not units or len({u.unit_id for u in units}) != len(units):
            raise ValueError("Expected a nonempty corpus with unique unit IDs")
        provenance = [asdict(unit) for unit in units]
        digest = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
        manifest = json.dumps({
            "version": 1, "encoder": encoder.settings, "corpus_hash": digest,
            "units": [{k: v for k, v in row.items() if k != "text"} for row in provenance],
        }, sort_keys=True)
        if path.exists():
            with np.load(path, allow_pickle=False) as stored:
                if stored["manifest"].item() != manifest:
                    raise ValueError("Dense index configuration or corpus changed; use a new index path")
                return cls(units, stored["vectors"], encoder)
        vectors = encoder.encode([u.text for u in units])
        retriever = cls(units, vectors, encoder)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                np.savez(handle, vectors=vectors, manifest=manifest)
                handle.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        return retriever

    def retrieve_scored(self, query, *, regime, doc_id=None, top_k=None):
        if top_k is not None and (type(top_k) is not int or top_k < 1):
            raise ValueError("top_k must be a positive integer")
        if regime == "open-corpus":
            positions = np.arange(len(self.units))
            vectors = self.vectors
        elif regime == "oracle-document":
            if doc_id not in self.doc_positions:
                raise ValueError(f"Unknown oracle manual: {doc_id}")
            positions = self.doc_positions[doc_id]
            vectors = self.vectors[positions]
        else:
            raise ValueError(f"Unknown regime: {regime}")
        vector = _normalize(self.encoder.encode([query], query=True), 1)[0]
        scores = vectors @ vector
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [(self.units[positions[i]], float(scores[i])) for i in order]

    def retrieve(self, query, *, regime, doc_id=None, top_k=None):
        """Return ranked Units with the same interface as BM25Retriever."""
        return [unit for unit, _ in self.retrieve_scored(
            query, regime=regime, doc_id=doc_id, top_k=top_k,
        )]
