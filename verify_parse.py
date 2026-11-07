"""Check that the parsed corpus lines up with the benchmark's gold page labels.

Three gates per manual:

  pages    every gold page number appears in the parsed output
  snippet  the gold answer snippet is found on its gold page, measured only on
           rows the benchmark flags passed_strict_check -- those are the rows
           whose snippet is verbatim on the page in the authors' own parse, so
           they are the only fair test of whether we reproduced it
  quality  blank-page ratio and tokens per page, against the authors' own
           thresholds from their settings.yaml

A manual that fails the snippet gate is almost certainly the wrong PDF revision.

Usage:
    python verify_parse.py
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

DATASET = Path("data/TechManualQA_700.jsonl")
REGISTRY = Path("manuals.json")
PROCESSED = Path("data/processed")
STATS = PROCESSED / "parse_stats.json"
REPORT = Path("reports/parse_verification.md")

SNIPPET_MIN = 0.80  # per-manual match rate
BLANK_MAX = 0.20    # authors' blank_ratio_warn
TOKENS_MIN = 40     # authors' avg_tokens_warn


def normalize(text: str) -> str:
    """Fold away the differences that are not real mismatches: markdown emphasis
    pymupdf4llm adds, smart quotes, and whitespace."""
    text = unicodedata.normalize("NFKD", text.replace("\n", " "))
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = re.sub(r"[_*`#]", "", text)
    return re.sub(r"\s+", " ", text).casefold().strip()


def fragments(snippet: str) -> list[str]:
    """Split the gold snippet where it cannot be matched as one string: U+FFFD
    marks a character the benchmark lost to an encoding error, and gold snippets
    join multi-line answers with a literal backslash-n."""
    parts = re.split(r"[\ufffd\n]", snippet.replace("\n", "\n"))
    return [f for f in (normalize(p) for p in parts) if len(f) >= 4]


def load_pages(doc_id: str) -> dict[int, str]:
    path = PROCESSED / doc_id / f"{doc_id}_pages.jsonl"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return {r["page_num"]: normalize(r["markdown_content"]) for r in rows}


def check(doc_id: str, questions: list[dict], stats: dict) -> dict:
    pages = load_pages(doc_id)
    if not pages:
        return {"doc_id": doc_id, "parsed": False}

    gold = {int(q["gt_page_number"]) for q in questions
            if q["gt_page_number"] not in ("None", "", None)}
    # passed_strict_check is a JSON boolean while gt_page_number is a string, so
    # compare on str(). All 100 unanswerable rows also pass the strict check
    # (trivially, with "Not Answered"), so require a gold page too: that leaves
    # 386 testable rows across the corpus.
    strict = [q for q in questions
              if str(q["passed_strict_check"]) == "True"
              and q["gt_page_number"] not in ("None", "", None)]
    matched = sum(
        all(frag in pages.get(int(q["gt_page_number"]), "")
            for frag in fragments(q["gt_answer_snippet"]))
        for q in strict
    )
    return {
        "doc_id": doc_id, "parsed": True, "parsed_pages": len(pages),
        "missing_gold_pages": sorted(gold - set(pages)),
        "strict_rows": len(strict), "matched": matched,
        "rate": matched / len(strict) if strict else 0.0,
        "blank_ratio": stats.get("blank_ratio"),
        "tokens_per_page": stats.get("avg_tokens_per_page"),
    }


def verdict(r: dict) -> str:
    if not r["parsed"]:
        return "NOT PARSED"
    if r.get("scoring", "full") != "full":
        return f"SKIP: scoring={r['scoring']}, page labels unused"
    problems = []
    if r["missing_gold_pages"]:
        problems.append(f"{len(r['missing_gold_pages'])} gold pages absent")
    if r["rate"] < SNIPPET_MIN:
        problems.append("snippet rate low")
    if (r["blank_ratio"] or 0) > BLANK_MAX:
        problems.append("many blank pages")
    if r["tokens_per_page"] is not None and r["tokens_per_page"] < TOKENS_MIN:
        problems.append("sparse text")
    return "PASS" if not problems else "FAIL: " + ", ".join(problems)


def main() -> int:
    questions = defaultdict(list)
    with DATASET.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            questions[row["doc_id"].removesuffix(".pdf")].append(row)

    stats = {}
    if STATS.exists():
        stats = {s["doc_id"]: s for s in json.loads(STATS.read_text("utf-8"))}

    modes = {m["doc_id"]: m.get("scoring", "full")
             for m in json.loads(REGISTRY.read_text("utf-8"))}
    results = []
    for d in sorted(questions):
        r = check(d, questions[d], stats.get(d, {}))
        r["scoring"] = modes.get(d, "full")
        results.append(r)

    header = f"{'manual':<22}{'pages':>6}{'strict':>8}{'matched':>9}{'rate':>7}  verdict"
    lines = [header, "-" * len(header)]
    for r in results:
        if r["parsed"]:
            lines.append(f"{r['doc_id']:<22}{r['parsed_pages']:>6}{r['strict_rows']:>8}"
                         f"{r['matched']:>9}{r['rate']:>6.0%}  {verdict(r)}")
        else:
            lines.append(f"{r['doc_id']:<22}{'-':>6}{'-':>8}{'-':>9}{'-':>7}  NOT PARSED")

    done = [r for r in results if r["parsed"] and r["scoring"] == "full"]
    total_strict = sum(r["strict_rows"] for r in done)
    total_matched = sum(r["matched"] for r in done)
    overall = total_matched / total_strict if total_strict else 0.0
    lines += ["-" * len(header),
              f"{len(done)}/{len(results)} parsed; "
              f"{total_matched}/{total_strict} strict snippets matched ({overall:.1%})"]

    print("\n".join(lines))
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("# Parse verification\n\n```\n" + "\n".join(lines) + "\n```\n",
                      encoding="utf-8")
    return 0 if all(verdict(r).startswith(("PASS", "SKIP")) for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
