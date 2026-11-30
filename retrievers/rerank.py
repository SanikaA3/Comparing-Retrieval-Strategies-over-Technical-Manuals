"""Reorder a first-stage ranking's head with a cross-encoder."""

import re

from corpus import TARGET_TOKENS, Unit

MODEL = "BAAI/bge-reranker-base"


class CrossEncoderScorer:
    """Relevance scores for (query, passage) pairs encoded jointly.

    A bi-encoder must compress a passage into one vector before it sees the
    query. A cross-encoder reads both together, so it can weigh a passage
    against the question it is being asked about. The cost is one forward pass
    per candidate, which is why M2 reranks a pool instead of the whole corpus.
    """

    def __init__(self, *, revision, model=MODEL, device="cpu", batch_size=16,
                 local_only=False):
        if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
            raise ValueError("revision must be a 40-character checkpoint commit hash")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.settings = {"model": model, "revision": revision,
                         "max_length": TARGET_TOKENS}
        self.device = device
        self.batch_size = batch_size
        self.local_only = local_only
        self.model = None

    def score(self, query, texts):
        """One relevance score per passage, in the order supplied."""
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if not texts:
            return []
        if self.model is None:
            options = dict(revision=self.settings["revision"],
                           local_files_only=self.local_only)
            name = self.settings["model"]
            self.tokenizer = AutoTokenizer.from_pretrained(name, **options)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                name, **options).to(self.device).eval()
        scores = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            inputs = self.tokenizer(
                [query] * len(batch), batch, padding=True, truncation=True,
                max_length=TARGET_TOKENS, return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                logits = self.model(**inputs).logits
            scores.extend(logits.float().cpu().reshape(-1).tolist())
        return scores


class RerankRetriever:
    """Rescore the first `pool_size` candidates; leave the rest in place.

    Keeping the tail means the ranking still covers every candidate, so the
    shared evaluator can treat it as complete and compute MRR over the full
    distinct-page ranking exactly as it does for M1 and M1-H. Reranking only
    the head is also what makes M2 affordable: the cross-encoder runs
    `pool_size` times per question rather than once per corpus unit.
    """

    def __init__(self, first_stage, scorer, *, pool_size: int = 50):
        if type(pool_size) is not int or pool_size < 1:
            raise ValueError("pool_size must be a positive integer")
        self.first_stage = first_stage
        self.scorer = scorer
        self.pool_size = pool_size

    def retrieve_scored(
        self, query: str, *, regime: str, doc_id: str | None = None,
        top_k: int | None = None,
    ) -> list[tuple[Unit, float | None]]:
        """Rerank the pool over the complete ranking, then apply any limit."""
        if top_k is not None and (type(top_k) is not int or top_k < 1):
            raise ValueError("top_k must be a positive integer")
        ranking = self.first_stage.retrieve(query, regime=regime, doc_id=doc_id)
        head, tail = ranking[:self.pool_size], ranking[self.pool_size:]
        scores = self.scorer.score(query, [unit.text for unit in head])
        if len(scores) != len(head):
            raise ValueError("Scorer returned the wrong number of scores")
        order = sorted(range(len(head)), key=lambda i: (-scores[i], i))
        reranked = [(head[i], scores[i]) for i in order]
        # The tail never entered the pool, so it carries no cross-encoder score.
        return (reranked + [(unit, None) for unit in tail])[:top_k]

    def retrieve(self, query, *, regime, doc_id=None, top_k=None) -> list[Unit]:
        return [
            unit for unit, _ in self.retrieve_scored(
                query, regime=regime, doc_id=doc_id, top_k=top_k,
            )
        ]
