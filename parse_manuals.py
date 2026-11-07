"""Parse source PDFs into per-page Markdown.

Mirrors the dataset authors' parse_pdf.py, because our page numbers must line up
with the benchmark's gold page labels:

  - pymupdf4llm.to_markdown(..., page_chunks=True), versions pinned in
    requirements.txt to the ones in the authors' lockfile
  - page_num is the 1-based *physical* PDF page index, not the output row index,
    so blank pages are omitted while numbering stays aligned
  - the output path matches theirs, so their retrieval_benchmark.py can be run
    against this corpus unmodified as a cross-check

Usage:
    python parse_manuals.py              # every PDF in data/raw
    python parse_manuals.py apple_watch  # just these doc_ids
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pymupdf4llm

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
STATS = OUT_DIR / "parse_stats.json"


def parse(pdf_path: Path, out_path: Path) -> dict:
    """Write one JSONL row per non-blank page; return per-manual statistics."""
    pages = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True)
    kept, blank, tokens = 0, 0, []

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out:
        for index, page in enumerate(pages):
            markdown = page.get("text", "")
            if not markdown.strip():
                blank += 1
                continue
            tokens.append(len(markdown.split()))
            row = {
                "doc_id": pdf_path.name,
                "language": "en",
                "page_num": index + 1,  # physical PDF page, not row number
                "markdown_content": markdown.strip(),
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            kept += 1

    return {
        "doc_id": pdf_path.stem,
        "pdf_pages": len(pages),
        "pages_written": kept,
        "blank_pages": blank,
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
        print(f"  -> {row['pages_written']}/{row['pdf_pages']} pages kept, "
              f"{row['blank_ratio']:.1%} blank, {row['avg_tokens_per_page']} tokens/page")

    ordered = sorted(stats.values(), key=lambda s: s["doc_id"])
    STATS.write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8")
    print(f"\n{len(ordered)} manuals parsed -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
