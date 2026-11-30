"""Shared I/O, token budgets, and snapshot checks for the M3 experiment."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, replace
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

from corpus import Unit

ROOT = Path(__file__).resolve().parent
BGE_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
PROTOCOL = "m3-contextual-t4-nf4-v1"
DEFAULT_CONFIG = {
    "protocol": PROTOCOL,
    "generation_quantization": "bitsandbytes-nf4-double-fp16-v1",
    "unit": "para512",
    "bge_revision": BGE_REVISION,
    "encoder_limit": 512,
    "prefix_tokens": 64,
    "body_tokens": 444,
    "description_max_new_tokens": 96,
    "description_input_tokens": 8192,
    "rrf_k": 60,
    "top_pages": 5,
}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_jsonl(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def append_record(path, row):
    with Path(path).open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def resume_records(path, run_hash, key):
    """Recover only an interrupted final append, and reject other corruption."""
    path = Path(path)
    if not path.exists():
        return {}
    data = path.read_bytes()
    lines, offset, rows = data.splitlines(keepends=True), 0, {}
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            if i != len(lines) - 1 or line.endswith(b"\n"):
                raise ValueError(f"Corrupt checkpoint: {path}, line {i + 1}")
            with path.with_suffix(path.suffix + ".interrupted-tail").open("ab") as f:
                f.write(line)
            with path.open("r+b") as f:
                f.truncate(offset)
            break
        if row.get("run_hash") != run_hash:
            raise ValueError("Checkpoint belongs to different inputs/settings; use a new work directory")
        identity = row[key]
        if identity in rows:
            raise ValueError(f"Duplicate checkpoint ID: {identity}")
        rows[identity] = row
        offset += len(line)
    # A complete JSON object without a trailing newline is a valid last record.
    if rows and path.stat().st_size and not path.read_bytes().endswith(b"\n"):
        with path.open("ab") as f:
            f.write(b"\n")
    return rows


@contextmanager
def lock(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".m3.lock").open("a+b") as f:
        if os.name == "nt":
            import msvcrt
            f.seek(0, 2)
            if f.tell() == 0:
                f.write(b"0")
                f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == "nt":
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f, fcntl.LOCK_UN)


def versions():
    result = {"python": sys.version.split()[0]}
    for name in ("numpy", "torch", "transformers", "tokenizers", "accelerate", "nltk", "rank-bm25", "bitsandbytes"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def source_hashes():
    files = ["corpus.py", "manuals.json", "data/TechManualQA_700.jsonl",
             "baseline_model.py", "configs/baselines.json", "configs/model_lock.json",
             "retrievers/dense.py", "retrievers/bm25.py", "retrievers/hybrid.py",
             "evaluation/metrics.py", "evaluation/retrieval.py", "m3_common.py", "m3_pipeline.py", "m3_nf4.py"]
    files += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT / "data/processed").glob("*/*_pages.jsonl"))]
    return {n: file_hash(ROOT / n) for n in files}


def token_count(tokenizer, text, special=False):
    return len(tokenizer(text, add_special_tokens=special, truncation=False, verbose=False)["input_ids"])


def trim_text(text, budget, count):
    """Keep an exact source substring; never decode and rewrite source text."""
    if budget < 0:
        raise ValueError("Negative token budget")
    if count(text) <= budget:
        return text
    lo, hi, best = 0, len(text), ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[:mid]
        if count(candidate) <= budget:
            best, lo = candidate, mid + 1
        else:
            hi = mid - 1
    return best


def build_views(units, prefixes, tokenizer, config):
    """Match body text exactly between the control and contextual conditions."""
    ids = {u.unit_id for u in units}
    if ids != set(prefixes):
        raise ValueError(f"Prefix coverage mismatch: missing={len(ids-set(prefixes))}, extra={len(set(prefixes)-ids)}")
    plain, contextual, audit = [], [], []
    count = lambda text: token_count(tokenizer, text)
    for unit in units:
        prefix = prefixes[unit.unit_id]["prefix"]
        if not prefix.strip() or count(prefix) > config["prefix_tokens"]:
            raise ValueError(f"Invalid contextual prefix: {unit.unit_id}")
        body = trim_text(unit.text, config["body_tokens"], count)
        joined = prefix + "\n\n" + body
        # Preserve a common body even if tokenization at the separator changes.
        while token_count(tokenizer, joined, special=True) > config["encoder_limit"]:
            body = body[:-1]
            joined = prefix + "\n\n" + body
        if not body.strip():
            raise ValueError(f"No source body fits: {unit.unit_id}")
        plain.append(replace(unit, text=body))
        contextual.append(replace(unit, text=joined))
        audit.append({"unit_id": unit.unit_id, "original_tokens": count(unit.text),
                      "body_tokens": count(body), "prefix_tokens": count(prefix),
                      "indexed_tokens": token_count(tokenizer, joined, special=True),
                      "body_truncated": body != unit.text,
                      "original_sha256": digest(unit.text), "body_sha256": digest(body)})
    return {"original": list(units), "matched": plain, "contextual": contextual}, audit


def load_snapshot(work):
    work = Path(work)
    manifest = json.loads((work / "snapshot.json").read_text(encoding="utf-8"))
    if manifest.get("snapshot_hash") != digest({k: v for k, v in manifest.items() if k != "snapshot_hash"}):
        raise ValueError("Snapshot manifest changed")
    if manifest["source_hashes"] != source_hashes():
        raise ValueError("Source/data changed since snapshot; use a new work directory")
    for name, expected in manifest["files"].items():
        if file_hash(work / name) != expected:
            raise ValueError(f"Snapshot file changed: {name}")
    units = [Unit(**r) for r in read_jsonl(work / "units.jsonl")]
    pages = [Unit(**r) for r in read_jsonl(work / "pages.jsonl")]
    questions = list(read_jsonl(work / "questions.jsonl"))
    return manifest, units, pages, questions


def bind_run(directory, identity):
    directory = Path(directory)
    fingerprint = digest(identity)
    path = directory / "run_identity.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8"))["run_hash"] != fingerprint:
            raise ValueError(f"Run settings changed: use a different output directory from {directory}")
    else:
        atomic_json(path, {"run_hash": fingerprint, **identity})
    return fingerprint


def unique_pages(ranked_ids, unit_index, page_index, k=5):
    selected, seen = [], set()
    for uid in ranked_ids:
        unit = unit_index[uid]
        key = (unit.doc_id, unit.page_num)
        if key not in seen:
            selected.append(page_index[key])
            seen.add(key)
            if len(selected) == k:
                break
    return selected
