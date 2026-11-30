"""Resume Fast100 without changing inputs, using bounded-memory SDPA prefill.

Query rows are processed in blocks; every row retains its complete original
key/value sequence and mask. This is not sliding-window attention or truncation.
See https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.scaled_dot_product_attention.html
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

PATCH_ID = "sdpa-query-blocks-256-v1"
QUERY_BLOCK = 256


def make_blocked_sdpa(original, block_size=QUERY_BLOCK):
    if not isinstance(block_size, int) or block_size < 1:
        raise ValueError("block_size must be a positive integer")

    def blocked(query, key, value, attn_mask=None, dropout_p=0.0,
                is_causal=False, *, scale=None, enable_gqa=False):
        import torch
        length, key_length = query.shape[-2], key.shape[-2]
        # This patch is for inference. Keep other uses identical to PyTorch.
        if length <= block_size or dropout_p != 0.0 or torch.is_grad_enabled():
            return original(query, key, value, attn_mask=attn_mask,
                            dropout_p=dropout_p, is_causal=is_causal,
                            scale=scale, enable_gqa=enable_gqa)
        if is_causal and attn_mask is not None:
            raise ValueError("SDPA cannot combine is_causal=True and an explicit mask")
        if attn_mask is not None and attn_mask.shape[-2] not in (1, length):
            raise ValueError("Unexpected query dimension in SDPA mask")
        outputs = []
        key_positions = torch.arange(key_length, device=query.device) if is_causal else None
        for start in range(0, length, block_size):
            stop = min(start + block_size, length)
            if is_causal:
                # PyTorch SDPA uses upper-left causal alignment, even for L != S.
                positions = torch.arange(start, stop, device=query.device)
                mask = key_positions.unsqueeze(0) <= positions.unsqueeze(1)
            elif attn_mask is not None and attn_mask.shape[-2] != 1:
                mask = attn_mask[..., start:stop, :]
            else:
                mask = attn_mask
            outputs.append(original(query[..., start:stop, :], key, value,
                attn_mask=mask, dropout_p=0.0, is_causal=False,
                scale=scale, enable_gqa=enable_gqa))
        return torch.cat(outputs, dim=-2)

    return blocked


@contextmanager
def attention_patch():
    import torch.nn.functional as functional
    from m3_nf4 import NF4QwenGenerator
    native = functional.scaled_dot_product_attention
    inherited_generate = NF4QwenGenerator.generate
    owned_generate = NF4QwenGenerator.__dict__.get("generate")

    def recorded_generate(self, messages):
        result = inherited_generate(self, messages)
        return {**result, "attention_execution_patch": PATCH_ID,
                "attention_query_block_size": QUERY_BLOCK,
                "prompt_or_context_changed_by_patch": False}

    functional.scaled_dot_product_attention = make_blocked_sdpa(native)
    NF4QwenGenerator.generate = recorded_generate
    try:
        yield
    finally:
        functional.scaled_dot_product_attention = native
        if owned_generate is None:
            delattr(NF4QwenGenerator, "generate")
        else:
            NF4QwenGenerator.generate = owned_generate


def gpu_check():
    """Test the actual allocated GPU before loading the eight-billion model."""
    import torch
    import torch.nn.functional as functional
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    native = functional.scaled_dot_product_attention
    blocked = make_blocked_sdpa(native, block_size=32)
    torch.manual_seed(42)
    with torch.inference_mode():
        query = torch.randn(1, 4, 97, 64, device="cuda", dtype=torch.float16)
        key = torch.randn(1, 2, 97, 64, device="cuda", dtype=torch.float16)
        value = torch.randn_like(key)
        expected = native(query, key, value, is_causal=True, enable_gqa=True)
        actual = blocked(query, key, value, is_causal=True, enable_gqa=True)
        torch.testing.assert_close(actual, expected, atol=0.005, rtol=0.005)
        del query, key, value, expected, actual
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        # Qwen3-8B attention dimensions, at the unchanged 8192-token input limit.
        query = torch.randn(1, 32, 8192, 128, device="cuda", dtype=torch.float16)
        key = torch.randn(1, 8, 8192, 128, device="cuda", dtype=torch.float16)
        value = torch.randn_like(key)
        actual = make_blocked_sdpa(native)(query, key, value, is_causal=True, enable_gqa=True)
        assert actual.shape == query.shape and torch.isfinite(actual).all().item()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 2**30
        del query, key, value, actual
    torch.cuda.empty_cache()
    print(f"T4 attention check passed: 8192 tokens, block=256, peak allocated={peak:.2f} GiB (attention test only)", flush=True)


def patch_record(work):
    from m3_common import atomic_json, file_hash
    path = work / "attention_execution_patch.json"
    prefix_path = work / "prefixes/prefixes.jsonl"
    rows = [json.loads(line) for line in prefix_path.read_text(encoding="utf-8").splitlines()] if prefix_path.exists() else []
    old = [r["unit_id"] for r in rows if r.get("attention_execution_patch") != PATCH_ID]
    identity = {"patch_id": PATCH_ID, "script_sha256": file_hash(__file__),
                "query_block_size": QUERY_BLOCK, "unchanged_prompt_and_token_budgets": True}
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["identity"] != identity:
            raise ValueError("Attention patch changed; preserve this run and use a new output directory")
    else:
        saved = {"identity": identity, "created_utc": datetime.now(timezone.utc).isoformat(),
                 "completed_before_patch": len(rows), "unit_ids_before_patch": [r["unit_id"] for r in rows],
                 "pre_patch_units": old,
                 "note": "Existing descriptions retained. New descriptions use query-blocked SDPA with full keys and unchanged prompts; floating-point differences are possible."}
        atomic_json(path, saved)
    print(f"Saved descriptions: {len(rows)}/100. Resume missing descriptions with bounded-memory attention.", flush=True)
    return saved


def annotate_results(work):
    from m3_common import atomic_json, file_hash
    patch = json.loads((work / "attention_execution_patch.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (work / "prefixes/prefixes.jsonl").read_text(encoding="utf-8").splitlines()]
    patched = sum(row.get("attention_execution_patch") == PATCH_ID for row in rows)
    old = len(rows) - patched
    note_en = (f"Execution note: {old} descriptions were retained from before a T4 out-of-memory interruption; "
               f"{patched} used query-blocked SDPA (256 query rows per call, full keys/values and original masks). "
               "Model checkpoint, NF4 precision, prompts, context limits and sampling remained unchanged. "
               "Floating-point execution differences are possible; the saved per-description records identify the implementation used.")
    note_ko = (f"실행 기록: T4 메모리 오류 이전의 설명 {old}개를 유지했고, {patched}개는 attention을 Query 256개씩 나누어 계산했습니다. "
               "모든 Key/Value와 원래 마스크를 유지했으며 모델·NF4 정밀도·프롬프트·문맥 길이·표본은 바꾸지 않았습니다. "
               "부동소수점 계산 차이가 있을 수 있으며 설명별 기록에 계산 방식이 표시됩니다.")
    for name in ("report_draft_EN_KO.txt", "slide_notes_EN_KO.txt"):
        path = work / name
        text = path.read_text(encoding="utf-8")
        marker = "\n\nATTENTION EXECUTION NOTE\n"
        path.write_text(text.split(marker)[0] + marker + note_en + "\n\n" + note_ko + "\n", encoding="utf-8")
    path = work / "experiment_summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["attention_execution_patch"] = {**patch["identity"], "descriptions_before_patch": old, "descriptions_with_patch": patched}
    atomic_json(path, summary)
    path = work / "completion.json"
    completion = json.loads(path.read_text(encoding="utf-8"))
    completion["files"] = {name: file_hash(work / name) for name in completion["files"]}
    completion["files"]["attention_execution_patch.json"] = file_hash(work / "attention_execution_patch.json")
    completion["attention_patch_id"] = PATCH_ID
    atomic_json(path, completion)
    print(note_en, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--stage", required=True, choices=("check", "prepare", "prefixes", "retrieve"))
    args = parser.parse_args()
    work = args.work_dir.resolve()
    if args.stage == "check":
        gpu_check()
        return
    script = Path(__file__).with_name("m3_fast100.py")
    if args.stage == "prefixes":
        from m3_common import lock
        with lock(work):
            patch_record(work)
    sys.argv = [str(script), "--work-dir", str(work), "--stage", args.stage]
    if args.stage == "prefixes":
        with attention_patch():
            runpy.run_path(str(script), run_name="__main__")
    else:
        runpy.run_path(str(script), run_name="__main__")
    if args.stage == "retrieve":
        annotate_results(work)


if __name__ == "__main__":
    main()
