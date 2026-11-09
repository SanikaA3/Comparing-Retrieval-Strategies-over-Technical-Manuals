from collections.abc import Iterable
from corpus import Unit


PageKey = tuple[str, int]
CUTOFFS = (1, 3, 5, 10)

def unique_pages(ranked_units: Iterable[Unit]) -> list[PageKey]:
    """return distinct manual/page pairs in first-appearance order"""
    seen = set()
    pages = []
    for unit in ranked_units:
        page = (unit.doc_id, unit.page_num)
        if page not in seen:
            seen.add(page)
            pages.append(page)
            
    return pages

def _distinct_pages(pages: Iterable[PageKey]) -> list[PageKey]:
    """remove duplicate page pairs"""
    return list(dict.fromkeys(pages))

def recall_at_k(
    ranked_pages: Iterable[PageKey],
    gold_pages: Iterable[PageKey],
    k: int
) -> float | None:
    if k < 1:
        raise ValueError("k must be positive")
    """return the fraction of gold pages in first k distinct pages"""
    
    gold = set(gold_pages)
    if not gold:
        return None
    
    retrieved = set(_distinct_pages(ranked_pages)[:k])
    return len(retrieved & gold) / len(gold)

def first_relevant_rank(
    ranked_pages: Iterable[PageKey],
    gold_pages: Iterable[PageKey]
) -> int | None: 
    """return first relevant page's one-based rank, or None if absent"""
    gold = set(gold_pages)
    for rank, page in enumerate(_distinct_pages(ranked_pages), start=1):
        if page in gold: 
            return rank
    return None

def reciprocal_rank(
    ranked_pages: Iterable[PageKey],
    gold_pages: Iterable[PageKey],
    k: int | None = None,
) -> float | None:
    """return reciprocal rank"""
    if k is not None and k < 1:
        raise ValueError("k must be positive")
    gold = set(gold_pages)
    if not gold:
        return None
    rank = first_relevant_rank(ranked_pages, gold)
    if rank is None or (k is not None and rank > k):
        return 0.0
    
    return 1.0 / rank

def score_ranking(
    ranked_units: Iterable[Unit],
    gold_pages: Iterable[PageKey],
    *,
    ranking_complete: bool=False,
) -> dict:
    """calculate one question's page-level recall and reciprocal ranks"""
    if not isinstance(ranking_complete, bool):
        raise ValueError("ranking_complete must be a boolean")
    
    pages = unique_pages(ranked_units)
    gold = set(gold_pages)
    
    if not gold:
        return{
            "status": "skipped",
            "skip_reason": "no_gold_page",
            "first_relevant_page_rank": None,
            **{f"recall_at_{k}": None for k in CUTOFFS},
            "reciprocal_rank_at_10": None,
            "reciprocal_rank": None,
        }
        
    if pages and not ranking_complete and len(pages) < max(CUTOFFS):
        raise ValueError("Incomplete ranking must contain at least 10 distinct pages to calculate all requested metrics")
    
    return {
        "status": "evaluated",
        "skip_reason": None,
        "first_relevant_page_rank": first_relevant_rank(pages, gold),
        **{
            f"recall_at_{k}": recall_at_k(pages, gold, k) for k in CUTOFFS
        },
        "reciprocal_rank_at_10": reciprocal_rank(pages, gold, k=10),
        "reciprocal_rank": (
            reciprocal_rank(pages, gold) if ranking_complete else None
        ),
    }