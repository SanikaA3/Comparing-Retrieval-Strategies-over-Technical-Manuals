"""Invariant checks on the parsed corpus and the retrieval units.

Checks the whole chain, because each link can fail independently:

    PDF page content  ->  pages.jsonl row  ->  para512 unit

The first link is the one that failed silently: pymupdf4llm renders some pages
empty and the authors' parser drops them, which discarded 20 pages of real text
including a gold page for 4 scored questions.

verify_parse.py asks whether the corpus matches the benchmark's gold labels.
This asks whether the code is self-consistent -- the questions a bad chunker
would fail silently. It caught two real defects: units four times over the token
budget on a table pymupdf4llm had flattened into one row, and manuals placed by
hand never being recorded in the manifest.

Expected exceptions are declared in manuals.json (known_unreachable_pages), so a
documented limitation does not look like a regression.

Usage:
    python audit_corpus.py
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pymupdf

import corpus

REGISTRY = Path("manuals.json")
# A unit may be rejoined on whitespace or on <br>, so content is compared with
# all separators collapsed away.
SEPARATORS = re.compile(r"(?:<br\s*/?>|\s)+", re.I)


def main() -> int:
    failures = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
        if not ok:
            failures.append(name)

    registry = {m["doc_id"]: m for m in json.loads(REGISTRY.read_text(encoding="utf-8"))}
    pages = corpus.load_units(unit="page")
    chunks = corpus.load_units(unit="para512")
    present = {(u.doc_id, u.page_num) for u in pages}
    questions = corpus.load_questions()

    print("A. PAGE CORPUS")
    check("no empty page text", all(u.text.strip() for u in pages))
    check("unit ids unique", len({u.unit_id for u in pages}) == len(pages))

    print("\nB. GOLD REACHABILITY (scored manuals only)")
    expected = {(d, p) for d, m in registry.items()
                for p in m.get("known_unreachable_pages", [])}
    missing = sorted({(q["doc"], q["gold_page"]) for q in questions
                      if q["scoring"] == "full" and q["answerable"]
                      and (q["doc"], q["gold_page"]) not in present} - expected)
    check("every gold page reachable, bar documented exceptions",
          not missing, str(missing))

    print("\nC. PARA512 UNITS")
    check("unit ids unique", len({u.unit_id for u in chunks}) == len(chunks))
    check("every unit maps to an existing page",
          all((u.doc_id, u.page_num) in present for u in chunks))
    check("every page yields at least one unit",
          {(u.doc_id, u.page_num) for u in chunks} == present)
    over = [(u.unit_id, corpus.token_len(u.text)) for u in chunks
            if corpus.token_len(u.text) > corpus.TARGET_TOKENS]
    check(f"every unit within {corpus.TARGET_TOKENS} tokens", not over,
          f"{len(over)} over: {over[:3]}")

    print("\nD. PASSTHROUGH AND CONTENT PRESERVATION")
    grouped: dict[tuple[str, int], list[str]] = {}
    for u in chunks:
        grouped.setdefault((u.doc_id, u.page_num), []).append(u.text)

    altered, lost = [], []
    for page in pages:
        units = grouped[(page.doc_id, page.page_num)]
        if corpus.token_len(page.text) <= corpus.TARGET_TOKENS:
            if len(units) != 1 or units[0] != page.text:
                altered.append(page.unit_id)
        dropped = (Counter(SEPARATORS.sub("", page.text))
                   - Counter(SEPARATORS.sub("", "".join(units))))
        if dropped:
            lost.append((page.unit_id, sum(dropped.values())))
    check("pages within budget pass through unchanged", not altered, str(altered[:3]))
    check("no character lost from any page", not lost, str(lost[:3]))

    print()
    print("E. PDF COVERAGE (does the corpus contain the whole manual?)")
    absent, image_only = [], 0
    for doc in corpus.doc_ids():
        pdf = pymupdf.open(f"data/raw/{doc}.pdf")
        for i in range(pdf.page_count):
            if (doc, i + 1) in present:
                continue
            page = pdf[i]
            if page.get_text("text").strip():
                absent.append((doc, i + 1))
            elif page.get_images(full=True) or page.get_drawings():
                image_only += 1
        pdf.close()
    check("no page with extractable text missing from the corpus",
          not absent, f"{len(absent)} missing: {absent[:5]}")
    print(f"  (image-only pages, no text layer, unavoidable: {image_only})")
    recovered = sum(u.extraction == "raw_fallback" for u in pages)
    print(f"  (pages recovered by the raw-text fallback: {recovered})")
    print(f"\n{len(pages)} page units, {len(chunks)} para512 units")
    print("RESULT:", "all checks passed" if not failures
          else f"{len(failures)} failed: {failures}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
