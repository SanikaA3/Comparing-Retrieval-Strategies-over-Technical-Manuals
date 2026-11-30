"""Explicit T4/NF4 runtime. Original project source files are not modified."""
import importlib
import importlib.metadata
from pathlib import Path

from baseline_model import QwenGenerator, GenerationError, ContextBudgetError
from m3_common import atomic_json, write_jsonl, bind_run, versions

QUANTIZATION = "bitsandbytes-nf4-double-fp16-v1"
QUANTIZATION_SETTINGS = {
    "load_in_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_use_double_quant": True,
    "bnb_4bit_compute_dtype": "float16",
}


def quantization_config():
    import torch
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(**{
        **QUANTIZATION_SETTINGS, "bnb_4bit_compute_dtype": torch.float16,
    })


class NF4QwenGenerator(QwenGenerator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.device != "cuda" or self.dtype != "float16":
            raise ValueError("The T4 package requires device=cuda and dtype=float16")

    @property
    def runtime_info(self):
        info = super().runtime_info
        info["quantization"] = QUANTIZATION
        info["quantization_settings"] = dict(QUANTIZATION_SETTINGS)
        try:
            info["packages"]["bitsandbytes"] = importlib.metadata.version("bitsandbytes")
        except importlib.metadata.PackageNotFoundError:
            info["packages"]["bitsandbytes"] = None
        return info

    def _load_model(self):
        if self._model is not None:
            return
        self._load_tokenizer()
        torch = importlib.import_module("torch")
        if not torch.cuda.is_available():
            raise GenerationError("The T4/NF4 runtime needs an allocated CUDA GPU")
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        try:
            model = self._transformers.AutoModelForCausalLM.from_pretrained(
                self.model_id, revision=self.revision,
                torch_dtype=torch.float16, device_map={"": "cuda:0"},
                quantization_config=quantization_config(),
                low_cpu_mem_usage=True, attn_implementation="sdpa",
                local_files_only=self.local_files_only, trust_remote_code=False,
            )
            model.eval()
            actual = getattr(model.config, "_commit_hash", None)
            if actual is not None and actual.lower() != self.revision:
                raise GenerationError("Loaded model revision differs from the requested revision")
            limit = getattr(model.config, "max_position_embeddings", None)
            if isinstance(limit, int) and self.max_input_tokens + self.max_new_tokens > limit:
                raise ContextBudgetError("Input plus output budget exceeds model context limit")
        except Exception as error:
            raise GenerationError(f"Could not load the NF4 model on CUDA: {error}") from error
        self._model, self._torch = model, torch
        self._hardware = torch.cuda.get_device_name(0)


def make_judge_backend(model_id, revision, tokenizer_revision, max_new_tokens):
    from evaluation.answer.judge_backends import TransformersJudgeBackend
    backend = TransformersJudgeBackend(
        model_id=model_id, revision=revision, tokenizer_revision=tokenizer_revision,
        max_new_tokens=max_new_tokens,
        model_kwargs={"device_map": {"": "cuda:0"}, "torch_dtype": "float16",
                      "quantization_config": quantization_config(),
                      "low_cpu_mem_usage": True, "attn_implementation": "sdpa",
                      "trust_remote_code": False},
        tokenizer_kwargs={"trust_remote_code": False},
    )
    backend.load()
    return backend


def run_evaluate_nf4(*, predictions_path, output_dir, population, judge,
                     model_id, revision, tokenizer_revision, device, dtype):
    """Reuse baseline lexical/judge logic with quantization in cache identity."""
    from evaluation.answer.cli import run_evaluate, _add_judge_manifest_fields
    from evaluation.answer.run_llm_judge import JudgeRunConfig, run_judge_batch
    from evaluation.answer.llm_judge import aggregate_judge_report
    if not judge or device != "cuda" or dtype != "float16":
        raise ValueError("NF4 judge requires judge=True, device=cuda, dtype=float16")
    out = Path(output_dir)
    max_new_tokens, pass_threshold = 256, 4
    config = JudgeRunConfig(
        model_id=model_id, revision=revision, tokenizer_revision=tokenizer_revision,
        max_new_tokens=max_new_tokens, device=device, dtype=dtype, quantization=QUANTIZATION,
    )
    bind_run(out, {"judge_config": config.cache_configuration(),
                   "quantization_settings": QUANTIZATION_SETTINGS, "packages": versions()})
    # This is the existing lexical/abstention path. Raw generation text is kept.
    base = run_evaluate(predictions_path=predictions_path, output_dir=out,
                        population=population, judge=False)
    backend = make_judge_backend(model_id, revision, tokenizer_revision, max_new_tokens)
    checkpoint = out / "judge_checkpoint.jsonl"
    rows = run_judge_batch(base["results"], backend=backend, config=config, checkpoint_path=checkpoint)
    report = aggregate_judge_report(rows, pass_threshold=pass_threshold)
    report["population"] = population
    report["quantization"] = QUANTIZATION
    manifest = base["manifest"]
    _add_judge_manifest_fields(
        manifest, judge_report=report, model_id=model_id, revision=revision,
        tokenizer_revision=tokenizer_revision, checkpoint_path=checkpoint,
        max_new_tokens=max_new_tokens, pass_threshold=pass_threshold, device=device, dtype=dtype,
    )
    manifest["judge_configuration"]["quantization"] = QUANTIZATION
    manifest["judge_configuration"]["quantization_settings"] = QUANTIZATION_SETTINGS
    write_jsonl(out / "per_question.jsonl", rows)
    atomic_json(out / "judge_report.json", report)
    atomic_json(out / "evaluation_manifest.json", manifest)
    return {**base, "results": rows, "manifest": manifest, "judge_report": report}
