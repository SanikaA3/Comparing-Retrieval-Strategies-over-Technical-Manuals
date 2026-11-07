"""Download the TechManualQA-700 source manuals.

Vendor URLs serve whatever revision is current, and a revised manual shifts
every page number -- which would silently invalidate the benchmark's gold page
labels. So we prefer an Internet Archive snapshot taken before the dataset was
released, and fall back to the live URL only if no snapshot exists.

A download is accepted only if it is a PDF with at least `min_pages` pages,
where `min_pages` is the highest gold page number the benchmark cites for that
manual. A shorter file is the wrong revision.

Usage:
    python fetch_manuals.py              # all manuals
    python fetch_manuals.py apple_watch  # just these doc_ids
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import requests
from pypdf import PdfReader

RELEASE_DATE = "20251022"  # TechManualQA-700 publication date on Zenodo
RAW_DIR = Path("data/raw")
REGISTRY = Path("manuals.json")
MANIFEST = Path("manifest.json")
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; techmanualqa-research)"}
TIMEOUT = 180


def snapshot_urls(url: str) -> list[tuple[str, str]]:
    """Archived copies of `url` from before the dataset's release, newest first."""
    params = {
        "url": url, "output": "json", "filter": "statuscode:200",
        "to": RELEASE_DATE, "limit": -5, "collapse": "digest",
    }
    try:
        rows = requests.get("https://web.archive.org/cdx/search/cdx",
                            params=params, headers=HEADERS, timeout=60).json()
    except Exception:
        return []
    stamps = [row[1] for row in rows[1:]]  # row 0 is the column header
    return [(s, f"https://web.archive.org/web/{s}id_/{url}") for s in reversed(stamps)]


def fetch(url: str, dest: Path) -> bool:
    """Stream `url` to `dest`. True if the result looks like a PDF."""
    try:
        with requests.get(url, headers=HEADERS, timeout=TIMEOUT, stream=True) as r:
            if r.status_code != 200:
                return False
            with dest.open("wb") as out:
                for chunk in r.iter_content(65536):
                    out.write(chunk)
    except Exception:
        return False
    with dest.open("rb") as f:
        return f.read(5) == b"%PDF-"


def page_count(path: Path) -> int | None:
    try:
        return len(PdfReader(str(path)).pages)
    except Exception:
        return None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def describe(doc_id: str, manual: dict, source: str, path: Path, pages: int) -> dict:
    return {
        "doc_id": doc_id, "name": manual["name"], "min_pages": manual["min_pages"],
        "status": "ok", "source": source, "pages": pages,
        "bytes": path.stat().st_size, "sha256": sha256(path),
    }


def acquire(manual: dict) -> dict:
    """Archived copies first, then the live URL; keep the first PDF long enough
    to cover this manual's gold page labels."""
    doc_id, url, need = manual["doc_id"], manual["url"], manual["min_pages"]
    dest = RAW_DIR / f"{doc_id}.pdf"
    stub = {"doc_id": doc_id, "name": manual["name"], "min_pages": need}

    # Check for an existing file first, so a manual placed here by hand -- some
    # have no reachable URL at all -- still gets its hash and page count
    # recorded in the manifest.
    cached = page_count(dest) if dest.exists() else None
    if cached is not None and cached >= need:
        return describe(doc_id, manual, "cached" if url else "local", dest, cached)

    if url is None:
        return {**stub, "status": "no_url"}

    for source, candidate in [*snapshot_urls(url), ("live", url)]:
        label = source if source == "live" else f"wayback:{source}"
        if not fetch(candidate, dest):
            continue
        pages = page_count(dest)
        if pages is None:
            print(f"    {label}: unreadable PDF")
        elif pages < need:
            print(f"    {label}: {pages} pages, need {need} -- wrong revision")
        else:
            return describe(doc_id, manual, label, dest, pages)

    dest.unlink(missing_ok=True)
    return {**stub, "status": "failed"}


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manuals = json.loads(REGISTRY.read_text(encoding="utf-8"))
    wanted = set(sys.argv[1:])
    if wanted:
        manuals = [m for m in manuals if m["doc_id"] in wanted]

    records = {}
    if MANIFEST.exists():
        records = {r["doc_id"]: r for r in json.loads(MANIFEST.read_text("utf-8"))}

    for manual in manuals:
        print(f"{manual['doc_id']}")
        record = acquire(manual)
        records[record["doc_id"]] = record
        detail = f"{record['pages']} pages" if record["status"] == "ok" else record["status"]
        print(f"  -> {record.get('source', '')} {detail}".rstrip())

    ordered = sorted(records.values(), key=lambda r: r["doc_id"])
    MANIFEST.write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8")
    good = sum(r["status"] == "ok" for r in ordered)
    print(f"\n{good}/{len(ordered)} acquired -> {MANIFEST}")
    return 0 if good == len(ordered) else 1


if __name__ == "__main__":
    raise SystemExit(main())
