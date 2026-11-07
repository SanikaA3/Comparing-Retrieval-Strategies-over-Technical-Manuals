"""Shared access to the parsed corpus and the benchmark questions.

Two retrieval units are available:

  "page"      one unit per page. This is the benchmark's own unit -- the dataset
              authors index whole pages and every gold label is a page number --
              so it is what we use to reproduce their numbers.

  "para512"   a page's blocks greedily packed into units of at most
              TARGET_TOKENS. A page that already fits is returned unchanged, so
              this alters only the ~26% of pages a 512-token encoder would
              truncate, where roughly 31% of all corpus tokens were discarded.

Either way a unit belongs to exactly one page, because blocks never cross page
boundaries in per-page Markdown. Page provenance is therefore exact and the gold
page labels stay directly usable. Unit ids are derived, not assigned, so they
are stable across reruns:

    page      "{doc_id}:p{page_num}"
    para512   "{doc_id}:p{page_num}:c{index}"
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

PROCESSED = Path("data/processed")
DATASET = Path("data/TechManualQA_700.jsonl")
REGISTRY = Path("manuals.json")

TARGET_TOKENS = 512
TOKENIZER = "BAAI/bge-small-en-v1.5"

_BLOCK_BREAK = re.compile(r"\n\s*\n")
_SENTENCE_END = re.compile(r"(?<=[.!?;:])\s+")
_LINE_BREAK = re.compile(r"<br\s*/?>", re.I)
_WHITESPACE = re.compile(r"\s+")

# Delimiters tried in order when a single block must be forced to fit, paired
# with the text used to rejoin so no content is altered. <br> matters because
# pymupdf4llm renders table cells with <br> and no surrounding spaces, so some
# blocks have no whitespace to split on at all.
_FALLBACKS = ((_SENTENCE_END, " "), (_LINE_BREAK, "<br>"), (_WHITESPACE, " "))


@lru_cache(maxsize=1)
def _tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TOKENIZER)


def token_len(text: str) -> int:
    """Length of `text` under the retrieval encoder's own tokenizer."""
    return len(_tokenizer()(text, add_special_tokens=True,
                            truncation=False)["input_ids"])


def _table_header(lines: list[str]) -> list[str]:
    """Header and separator lines of a markdown table, or [] if not a table."""
    if (len(lines) >= 2 and lines[0].lstrip().startswith("|")
            and set(lines[1].strip()) <= set("|-: ")):
        return lines[:2]
    return []


def _pack(parts: list[str], prefix: str, joiner: str) -> list[str]:
    """Greedily group `parts` so each group plus `prefix` fits the budget."""
    groups, current = [], []
    for part in parts:
        if current and token_len(prefix + joiner.join(current + [part])) > TARGET_TOKENS:
            groups.append(prefix + joiner.join(current))
            current = [part]
        else:
            current.append(part)
    if current:
        groups.append(prefix + joiner.join(current))
    return groups


def _fit(text: str, prefix: str = "") -> list[str]:
    """Force `text` into pieces that fit, using ever finer delimiters.

    Needed because pymupdf4llm sometimes flattens a whole table into one row,
    which row-wise splitting cannot divide. Returns the first split where every
    piece fits; if none fully succeeds, returns the finest split reached rather
    than the unsplit original, since a partly reduced block still beats one
    oversized one. A piece with no usable delimiter is irreducible and the
    encoder truncates it.
    """
    if token_len(prefix + text) <= TARGET_TOKENS:
        return [prefix + text]

    best = [prefix + text]
    for delimiter, joiner in _FALLBACKS:
        parts = [p for p in delimiter.split(text) if p]
        if len(parts) < 2:
            continue
        pieces = _pack(parts, prefix, joiner)
        if max(token_len(p) for p in pieces) < max(token_len(b) for b in best):
            best = pieces
        if all(token_len(p) <= TARGET_TOKENS for p in pieces):
            return pieces
    return best
def split_block(block: str) -> list[str]:
    """Break one oversized block into pieces of at most TARGET_TOKENS.

    A markdown table is split row-wise with its header repeated in every piece,
    so no row is separated from its column names. Anything else is split at
    sentence ends. A row or sentence too long on its own is passed to _fit.
    """
    lines = block.split("\n")
    header = _table_header(lines)
    prefix = "\n".join(header) + "\n" if header else ""
    parts = lines[len(header):] if header else _SENTENCE_END.split(block)
    joiner = "\n" if header else " "

    pieces, current = [], []
    for part in parts:
        if token_len(prefix + part) > TARGET_TOKENS:
            if current:
                pieces.append(prefix + joiner.join(current))
                current = []
            pieces.extend(_fit(part, prefix))
        elif current and token_len(prefix + joiner.join(current + [part])) > TARGET_TOKENS:
            pieces.append(prefix + joiner.join(current))
            current = [part]
        else:
            current.append(part)
    if current:
        pieces.append(prefix + joiner.join(current))
    return pieces


def pack_page(text: str) -> list[str]:
    """One page's blocks packed into units of at most TARGET_TOKENS.

    A page already within budget is returned verbatim, so para512 is identical
    to page granularity wherever no truncation would have occurred. Blank input
    yields no units at all: an empty string in a retrieval index is worse than
    useless, since BM25 scores a zero-length document and an embedding of "" is
    meaningless.
    """
    if not text.strip():
        return []
    if token_len(text) <= TARGET_TOKENS:
        return [text]

    pieces = []
    for block in (b.strip() for b in _BLOCK_BREAK.split(text)):
        if not block:
            continue
        pieces.extend(split_block(block) if token_len(block) > TARGET_TOKENS
                      else [block])
    return _pack(pieces, "", "\n\n")

@dataclass(frozen=True)
class Unit:
    """One retrieval unit."""
    unit_id: str
    doc_id: str  # manual name, without the .pdf suffix
    page_num: int  # physical PDF page, 1-based, matching the gold labels
    text: str
    extraction: str = "pymupdf4llm"  # or "raw_fallback" -- see parse_manuals.py


def doc_ids() -> list[str]:
    """Manuals that have been parsed, in sorted order."""
    if not PROCESSED.exists():
        return []
    return sorted(d.name for d in PROCESSED.iterdir()
                  if d.is_dir() and (d / f"{d.name}_pages.jsonl").exists())


def _pages(doc: str):
    """Rows of one manual's parsed page file."""
    with (PROCESSED / doc / f"{doc}_pages.jsonl").open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def load_units(docs: list[str] | None = None, unit: str = "page") -> list[Unit]:
    """Retrieval units for `docs` (default: every parsed manual).

    Units carry `extraction`, which is "raw_fallback" on the pages pymupdf4llm
    rendered empty and parse_manuals.py recovered with raw text extraction.
    Filter those out to reproduce the authors' corpus exactly.
    """
    if unit not in ("page", "para512"):
        raise ValueError(f"unknown unit {unit!r}; use 'page' or 'para512'")

    units = []
    for doc in doc_ids() if docs is None else docs:
        for row in _pages(doc):
            page, text = row["page_num"], row["markdown_content"]
            how = row.get("extraction", "pymupdf4llm")
            if unit == "page":
                units.append(Unit(f"{doc}:p{page}", doc, page, text, how))
            else:
                for i, chunk in enumerate(pack_page(text)):
                    units.append(Unit(f"{doc}:p{page}:c{i}", doc, page, chunk, how))
    return units


def page_index(docs: list[str] | None = None) -> dict[tuple[str, int], str]:
    """(doc_id, page_num) -> page text. Used for oracle-context lookups."""
    return {(u.doc_id, u.page_num): u.text for u in load_units(docs)}


def load_questions(docs: list[str] | None = None) -> list[dict]:
    """Benchmark rows for manuals we have parsed.

    The dataset mixes types -- gt_page_number is a string, passed_strict_check
    is a boolean -- so each row gains normalised fields and callers never repeat
    that handling:

        doc           doc_id without the .pdf suffix
        gold_page     int, or None when the question is unanswerable
        answerable    bool
        strict        bool: the snippet is verbatim on its gold page in the
                      authors' own parse. Only these rows can fairly be scored
                      by lexical containment.
        scoring       "full" (both retrieval and answer metrics), "answers_only"
                      (the manual is correct but re-paginated, so page labels are
                      unreliable), or "none" (wrong document). Set per manual in
                      manuals.json; callers filter on it.
    """
    modes = {m["doc_id"]: m.get("scoring", "full")
             for m in json.loads(REGISTRY.read_text(encoding="utf-8"))}
    available = set(doc_ids() if docs is None else docs)
    rows = []
    with DATASET.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc = row["doc_id"].removesuffix(".pdf")
            if doc not in available:
                continue
            page = row["gt_page_number"]
            row["doc"] = doc
            row["gold_page"] = None if page in ("None", "", None) else int(page)
            row["answerable"] = row["gold_page"] is not None
            row["strict"] = (str(row["passed_strict_check"]) == "True"
                             and row["answerable"])
            row["scoring"] = modes.get(doc, "full")
            rows.append(row)
    return rows


if __name__ == "__main__":
    questions = load_questions()
    print(f"{len(doc_ids())} manuals, {len(questions)} questions "
          f"({sum(q['answerable'] for q in questions)} answerable, "
          f"{sum(q['strict'] for q in questions)} strict)")
    for mode in ("page", "para512"):
        units = load_units(unit=mode)
        over = sum(token_len(u.text) > TARGET_TOKENS for u in units)
        print(f"  {mode:<8} {len(units):>6} units, {over} over {TARGET_TOKENS} tokens")
