"""Recover the frozen M3 first stage on CPU for the matched twin questions."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from retrievers.bm25 import BM25Retriever
from retrievers.dense import BGEEncoder, DenseRetriever, _normalize
from run_m4 import load_candidates, load_replay_units
from scripts.run_twin_retrieval import ROOT, matched_questions, read_jsonl


def recover(output, index_path, restore_saved_dense_head=False):
    # Import the published pilot helpers without editing or extracting the pilot.
    sys.path.insert(0, str(Path("m3_pilot/source").resolve()))
    from m3_fast100 import choose_chunks, fusion_order, partial_views
    from m3_common import file_hash, write_jsonl

    snapshot = json.loads((ROOT / "inputs/snapshot.json").read_text())
    for name, expected_hash in snapshot["files"].items():
        if file_hash(ROOT / "inputs" / name) != expected_hash:
            raise ValueError(f"Frozen pilot input changed: {name}")
    config = snapshot["config"]
    questions = matched_questions()
    units = load_replay_units("para512", ROOT / "inputs/units.jsonl")
    selected = choose_chunks(units, per_manual=5, seed=42)
    published_ids = json.loads((ROOT / "run_identity.json").read_text())["selected_ids"]
    assert [u.unit_id for u in selected] == published_ids
    prefixes = {row["unit_id"]: row for row in read_jsonl(ROOT / "prefixes/prefixes.jsonl")}
    from transformers import AutoTokenizer

    revision = config["bge_revision"]
    tokenizer = AutoTokenizer.from_pretrained(
        "BAAI/bge-small-en-v1.5", revision=revision, local_files_only=True,
    )
    views, audit = partial_views(units, selected, prefixes, tokenizer, config)
    assert audit == list(read_jsonl(ROOT / "token_budget_audit.jsonl"))
    encoder = BGEEncoder(revision=revision, device="cpu", batch_size=32, local_only=True)
    if not index_path.is_file():
        raise FileNotFoundError(f"Expected an existing original embedding cache: {index_path}")
    original = DenseRetriever.load_or_build(index_path, units, encoder)
    query_vectors = _normalize(
        encoder.encode([q["question_text"] for q in questions.values()], query=True), len(questions),
    )
    positions = {u.unit_id: i for i, u in enumerate(units)}
    selected_positions = [positions[u.unit_id] for u in selected]
    changed = [views["partial_m3_100"][i].text for i in selected_positions]
    contextual_vectors = original.vectors.copy()
    contextual_vectors[selected_positions] = _normalize(encoder.encode(changed), len(changed))
    output.mkdir(parents=True, exist_ok=False)
    candidates = ROOT / "top50_candidates.jsonl.gz"
    for variant, vectors in (("original", original.vectors),
                             ("partial_m3_100", contextual_vectors)):
        bm25 = BM25Retriever(views[variant])
        dense_scores = query_vectors @ vectors.T
        references = {
            ranker: load_candidates(candidates, f"{variant}-{ranker}")[0]
            for ranker in ("bm25", "dense", "hybrid")
        }
        predictions, checks = [], []
        for qi, (qid, q) in enumerate(questions.items()):
            sparse_order = [positions[u.unit_id] for u in bm25.retrieve(
                q["question_text"], regime="open-corpus",
            )]
            dense_order = np.argsort(-dense_scores[qi], kind="stable").tolist()
            saved_dense = [positions[uid] for uid in references["dense"][qid]]
            dense_differences = [
                {"rank": j, "cpu_id": units[a].unit_id, "saved_id": units[b].unit_id,
                 "cpu_score_gap": float(dense_scores[qi, a] - dense_scores[qi, b]),
                 "identical_indexed_text": views[variant][a].text == views[variant][b].text}
                for j, (a, b) in enumerate(zip(dense_order[:50], saved_dense), 1) if a != b
            ]
            restored = bool(
                restore_saved_dense_head and dense_differences
                and set(dense_order[:50]) == set(saved_dense)
                and [units[i].unit_id for i in sparse_order[:50]] == references["bm25"][qid]
            )
            if restored:
                # The original dense prefix is independently archived. Its
                # identical membership leaves the CPU dense tail disjoint.
                dense_order = saved_dense + dense_order[50:]
            orders = {
                "bm25": sparse_order, "dense": dense_order,
                "hybrid": fusion_order(sparse_order, dense_order, config["rrf_k"]),
            }
            ids = [units[i].unit_id for i in orders["hybrid"]]
            predictions.append({
                "question_id": qid, "method": f"{variant}-hybrid", "unit": "para512",
                "regime": "open-corpus", "ranking_complete": True, "ranked_unit_ids": ids,
            })
            check = {"question_id": qid, "dense_order_restored": restored,
                     "cpu_dense_differences": dense_differences}
            for ranker, order in orders.items():
                current = [units[i].unit_id for i in order[:50]]
                saved = references[ranker][qid]
                check[ranker] = {
                    "exact": current == saved, "same_set": set(current) == set(saved),
                    "first_difference": next((i for i, (a, b) in enumerate(zip(current, saved), 1)
                                              if a != b), None),
                }
            checks.append(check)
        write_jsonl(output / f"{variant}-hybrid.jsonl", predictions)
        write_jsonl(output / f"{variant}-audit.jsonl", checks)
        print(variant, {ranker: sum(r[ranker]["exact"] for r in checks)
                        for ranker in references}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--restore-saved-dense-head", action="store_true")
    args = parser.parse_args()
    recover(args.output, args.index, args.restore_saved_dense_head)
