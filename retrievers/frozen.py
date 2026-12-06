"""Replay a ranking recorded by an earlier run as a first stage."""

from corpus import Unit


class FrozenRanking:
    """A first stage that returns candidates an earlier run already chose.

    M3's contextual pilot saved its top candidates per question rather than a
    complete ranking, so M4 reorders those instead of re-running retrieval.
    That keeps M4 honest about what it measures: the gain from reranking M3's
    own candidate pool, with M3's descriptions and encoder exactly as published.

    Lookup is by question text because that is what the retriever contract
    passes through. The benchmark's question texts are unique, so the mapping is
    unambiguous. The regime is fixed by the saved run and checked on every call,
    so an open-corpus ranking can never be scored as oracle-document.
    """

    def __init__(self, rankings: dict[str, list[str]], units, *, regime: str):
        by_id = {unit.unit_id: unit for unit in units}
        unknown = {uid for ids in rankings.values() for uid in ids} - by_id.keys()
        if unknown:
            raise ValueError(
                f"{len(unknown)} ranked unit ids are absent from the corpus; "
                f"the saved run used a different chunking: {sorted(unknown)[:3]}"
            )
        self.regime = regime
        self.rankings = {
            query: [by_id[uid] for uid in ids] for query, ids in rankings.items()
        }

    def retrieve(self, query, *, regime, doc_id=None, top_k=None) -> list[Unit]:
        """The recorded candidates for `query`, in their recorded order."""
        if regime != self.regime:
            raise ValueError(f"Saved ranking is {self.regime}, not {regime}")
        if query not in self.rankings:
            raise KeyError(f"No saved ranking for question text: {query[:60]!r}")
        return self.rankings[query][:top_k]

    def retrieve_scored(self, query, *, regime, doc_id=None, top_k=None):
        """The same candidates, paired with a score of None.

        The saved run recorded an order, not the scores behind it, so there is
        nothing truthful to report per candidate. Completing the contract lets the
        source ranking be exported and scored on its own, without a reranker.
        """
        return [(unit, None)
                for unit in self.retrieve(query, regime=regime, doc_id=doc_id, top_k=top_k)]
