"""Parse source PDFs into per-page Markdown.

Mirrors the dataset authors' parse_pdf.py, because our page numbers must line up
with the benchmark's gold page labels:

  - pymupdf4llm.to_markdown(..., page_chunks=True), versions pinned in
    requirements.txt to the ones in the authors' lockfile
  - page_num is the 1-based *physical* PDF page index, not the output row index,
    so numbering is unaffected by which pages are written
  - the output path matches theirs, so their retrieval_benchmark.py can be run
    against this corpus unmodified as a cross-check

One deliberate deviation. The authors drop any page pymupdf4llm renders as
empty. On 20 pages across 6 manuals that discards text PyMuPDF can extract
perfectly well -- dyson_v12 page 7 alone holds 2110 characters and is the gold
page for 4 scored questions, which could otherwise never be retrieved. So when
pymupdf4llm yields nothing we fall back to raw text extraction and tag the row
`extraction: "raw_fallback"`. This is strictly additive: it adds reachable
pages and never shifts a page number. Rows are tagged so a strict reproduction
of the authors' corpus can exclude them.

Usage:
    python parse_manuals.py              # every PDF in data/raw
    python parse_manuals.py apple_watch  # just these doc_ids
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pymupdf
import pymupdf4llm

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
STATS = OUT_DIR / "parse_stats.json"


def parse(pdf_path: Path, out_path: Path) -> dict:
    """Write one JSONL row per page that has text; return per-manual statistics."""
    pages = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True)
    doc = pymupdf.open(pdf_path)

    kept = blank = fallback = 0
    tokens = []
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out:
        for index, page in enumerate(pages):
            markdown = page.get("text", "").strip()
            extraction = "pymupdf4llm"
            if not markdown:
                markdown = doc[index].get_text("text").strip()
                extraction = "raw_fallback"
            if not markdown:
                blank += 1
                continue
            fallback += extraction == "raw_fallback"
            tokens.append(len(markdown.split()))
            out.write(json.dumps({
                "doc_id": pdf_path.name,
                "language": "en",
                "page_num": index + 1,  # physical PDF page, not row number
                "markdown_content": markdown,
                "extraction": extraction,
            }, ensure_ascii=False) + "\n")
            kept += 1
    doc.close()

    return {
        "doc_id": pdf_path.stem,
        "pdf_pages": len(pages),
        "pages_written": kept,
        "blank_pages": blank,
        "raw_fallback_pages": fallback,
        "blank_ratio": round(blank / len(pages), 3) if pages else 0.0,
        "avg_tokens_per_page": round(sum(tokens) / len(tokens), 1) if tokens else 0.0,
    }


def main() -> int:
    pdfs = sorted(RAW_DIR.glob("*.pdf"))
    wanted = set(sys.argv[1:])
    if wanted:
        pdfs = [p for p in pdfs if p.stem in wanted]
    if not pdfs:
        print(f"no PDFs found in {RAW_DIR}")
        return 1

    stats = {}
    if STATS.exists():
        stats = {s["doc_id"]: s for s in json.loads(STATS.read_text("utf-8"))}

    for pdf in pdfs:
        print(pdf.stem)
        row = parse(pdf, OUT_DIR / pdf.stem / f"{pdf.stem}_pages.jsonl")
        stats[row["doc_id"]] = row
        print(f"  -> {row['pages_written']}/{row['pdf_pages']} pages kept "
              f"({row['raw_fallback_pages']} via raw fallback), "
              f"{row['blank_ratio']:.1%} blank, {row['avg_tokens_per_page']} tokens/page")

    ordered = sorted(stats.values(), key=lambda s: s["doc_id"])
    STATS.write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8")
    print(f"\n{len(ordered)} manuals parsed -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
