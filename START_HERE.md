# Task 3: Running the B0, B1, and B2 Baselines

This guide explains how to run baseline answer generation and evaluation using the existing processed manual corpus and evaluation framework.

The implementation includes GPU configuration, resumable generation, lexical answer evaluation, abstention statistics, LLM-as-judge evaluation, and result summaries.

Run all commands from the repository root unless stated otherwise.

## 0. Experiment Overview

| Condition | Questions | Input |
|---|---:|---|
| B0: closed-book | 595 | Question and target device name, without manual text |
| B1: oracle-document | 595 | Top five pages retrieved by BM25 from the correct manual |
| B1: open-corpus | 595 | Top five pages retrieved by BM25 from all 20 manuals |
| B2: oracle context | 480 | Complete gold-page text for questions with reliable page labels |

A complete run generates 2,265 answers.

All four conditions are compared on the same 480 answerable questions. B0 and both B1 conditions are additionally evaluated on the primary population of 595 questions: 510 answerable and 85 unanswerable.

Questions associated with three mismatched manuals are excluded from scoring, but those manuals remain in the open-corpus retrieval collection as distractors. Tesla questions are included in B0/B1 answer evaluation but excluded from B2 because their page labels are unreliable.

Default settings in `configs/baselines.json`:

- Model: `Qwen/Qwen3-8B`
- Device: one CUDA GPU
- Precision: BF16
- Thinking: disabled
- Decoding: greedy
- Seed: 42
- Maximum generated tokens: 256
- Maximum input tokens: 8,192
- Maximum context tokens: 6,144
- Retrieval unit: complete pages
- BM25 top-k: 5

Greedy decoding follows the project's existing experimental decisions. It is an experimental setting rather than the sampling configuration recommended by the model authors.

The model and tokenizer revisions are pinned in `configs/model_lock.json`. The preparation script reuses this revision instead of following changes to the model's `main` branch.

If experimental settings change, use a new output directory and rerun all conditions being compared.

## 1. Get the Code

For a fresh checkout:

```bash
git clone --branch baselines https://github.com/SanikaA3/Comparing-Retrieval-Strategies-over-Technical-Manuals.git
cd Comparing-Retrieval-Strategies-over-Technical-Manuals
```

This is a private repository, so authenticate with a GitHub account that has access.

If the repository is already cloned and the working tree is clean:

```bash
git fetch origin
git switch baselines
git pull --ff-only origin baselines
```

Save any local work before switching branches.

If using a downloaded ZIP instead, extract it and enter the actual project directory containing `scripts/`, `configs/`, and `run_baselines.py`.

Use a project directory with sufficient storage. Model weights require approximately 16 GB, with additional space needed for PyTorch, dependencies, and runtime outputs. Unless overridden by environment variables, caches are stored under the project's `.cache/` directory.

## 2. Set Up the Environment

Python 3.10 or newer is required; Python 3.11 is recommended.

If a suitable Python installation is already available:

```bash
bash scripts/setup_task3.sh
```

Alternatively, use Conda to provide Python 3.11:

```bash
conda create -n manualqa-task3 python=3.11 -y
conda activate manualqa-task3
bash scripts/setup_task3.sh
```

The setup script creates a project-local `.venv` and installs `requirements-task3.txt`.

On PACE or another managed cluster, load an available Python or Conda module first if required by the local environment.

Initial installation and model preparation require network access. Validate the installed PyTorch build and CUDA support in Step 4. If the cluster requires a specific CUDA-enabled PyTorch installation, install it in the project's `.venv` using the cluster's instructions, then rerun setup.

## 3. Download the Pinned Model and Run Preflight Checks

```bash
bash scripts/task3.sh prepare
bash scripts/task3.sh plan
bash scripts/task3.sh preflight
```

`prepare` downloads the model weights, tokenizer, and NLTK tokenization resources. It can be rerun and reuses cached downloads.

Downloading does not require a GPU. If compute nodes cannot access the internet, prepare the resources on a permitted network-enabled node using storage shared with the GPU node.

`plan` should report these generation counts:

- B0: 595
- B1 oracle-document: 595
- B1 open-corpus: 595
- B2: 480

`preflight` loads the tokenizer without loading the model weights. It checks that all 480 B2 gold-page contexts fit within the configured context and input budgets.

B2 does not silently truncate a gold page. If a context exceeds the budget, review the configuration before starting the experiments. Any budget increase must remain within the model's context limit and the GPU's capacity.

## 4. Allocate a GPU

Use a GPU allocation appropriate for your cluster account. Do not run model inference on a login node.

The default configuration requires a BF16-capable CUDA GPU. Plan for at least 24 GB of GPU memory and verify actual memory usage with the smoke test; a larger GPU provides more headroom.

From the repository root on an allocated GPU node:

```bash
nvidia-smi
.venv/bin/python -c "import torch; print('torch:', torch.__version__); print('cuda:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"
```

Confirm that the output includes `cuda: True` and the expected GPU name.

If the GPU does not support BF16, configure `float16` consistently before running any experimental conditions. CPU `float32` is available for explicit debugging but is not intended for the full experiment.

### Optional: Submit a Slurm Job

The repository includes `scripts/pace_task3.sbatch`.

Replace the placeholders with valid settings for your account:

```bash
sbatch --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION --gres=gpu:YOUR_GPU_TYPE:1 scripts/pace_task3.sbatch smoke
```

Omit or adapt options according to the cluster's allocation requirements. Add a QoS option if your account requires one.

Submit from the repository root. The template requests four CPUs, 48 GB of system memory, and eight hours; adjust these resources to fit the queue and workload.

Replace the final argument `smoke` with `full`, `calibrate`, or `judge` to submit another stage.

Wait for each stage to finish and inspect its outputs before starting dependent stages. Do not run multiple jobs that write to the same output directory.

## 5. Run the Smoke Test

On a GPU node:

```bash
bash scripts/task3.sh smoke
```

The smoke test runs:

- 12 B0 questions
- 12 B1 oracle-document questions
- 12 B1 open-corpus questions
- 10 B2 questions

The B0/B1 subsets contain the same 10 common answerable questions and two unanswerable questions. B2 uses those same 10 answerable questions.

This stage exercises generation, checkpointing, prediction export, lexical evaluation, abstention statistics, and summary generation.

Inspect:

```bash
cat results/smoke/summary.md
head -n 1 results/smoke/predictions/b0.jsonl
```

An `INCOMPLETE` or development-only summary is expected: the evaluator retains the declared full populations of 480 and 595 questions.

Before proceeding:

- Check that generated answers are nonempty.
- Confirm that no prediction has `generation_status` set to `failed`.
- Inspect a few B1/B2 examples and their saved context metadata.
- Check GPU memory usage and generation speed.

Smoke-test scores are not full benchmark results.

## 6. Run the Full Baselines and Basic Evaluation

```bash
bash scripts/task3.sh full
```

This command runs:

1. B2 context-budget preflight.
2. Answer generation for all four conditions.
3. BM25 retrieval evaluation in both retrieval regimes.
4. Lexical answer evaluation and abstention statistics.
5. Summary generation.

The model is reused within the generation process. A checkpoint is saved after each question.

### Resume an Interrupted Run

After a timeout or interruption, obtain a GPU allocation, return to the same project directory and environment, and rerun:

```bash
bash scripts/task3.sh full
```

Successful generations are skipped, and failed questions are retried.

The runner checks model, configuration, data, source-code, dependency, and subset fingerprints. It rejects incompatible attempts to reuse an existing run directory.

If those inputs have changed intentionally, use a new `--run-dir` as described in Step 9.

The `full` command does not run LLM-as-judge evaluation. Complete Step 7 separately.

## 7. Run LLM-as-Judge Evaluation

First run the supplied calibration cases on a GPU node:

```bash
bash scripts/task3.sh calibrate
```

Inspect:

- `results/judge_calibration/calibration_report.json`
- `results/judge_calibration/calibration_per_case.jsonl`
- `results/judge_calibration/calibration_manifest.json`

The 20 cases are synthetic calibration examples supplied with the evaluation framework. They are not benchmark results.

Check that `counts.failed` is zero, inspect judgment coverage, and review disagreements with the expected labels. A successfully completed calibration command does not guarantee that every individual judgment succeeded.

Once calibration has been inspected:

```bash
bash scripts/task3.sh judge
```

This evaluates the saved answers and updates the summaries without regenerating answers.

The formal judge uses a five-point scale, with scores of four or higher counted as passing. State this threshold when reporting judge pass rates.

Judge checkpoints are reused for identical answers, including between the primary and common evaluation populations.

By default, the judge uses the same pinned Qwen3 checkpoint as the answer generator. It receives the question, reference answer, and generated answer. This is not independent human fact-checking; interpret judge scores alongside lexical metrics and inspected error examples.

## 8. Collect and Share the Results

Inspect the final summary:

```bash
cat results/baselines/summary.md
```

Main outputs:

| Path | Contents |
|---|---|
| `results/baselines/summary.csv` | Common-population comparisons and separate primary-population results |
| `results/baselines/predictions/` | Per-question generated answers for all four conditions |
| `results/baselines/evaluation/` | Per-question scores, grouped metrics, abstention statistics, and judge results |
| `results/baselines/retrieval/` | BM25 Recall and MRR results |
| `results/baselines/run_manifest.json` | Model revision, configuration, and run fingerprints |
| `results/baselines/generation/` | Generation manifests, checkpoints, hardware information, and completion counts |

To package the results after calibration and evaluation:

```bash
tar -czf task3_results.tar.gz results/baselines results/judge_calibration configs/baselines.json configs/model_lock.json
```

Do not include the model cache or virtual environment.

If only basic evaluation has finished, share `results/baselines/` and the configuration files first, and clearly state that judge evaluation is pending.

Use actual outputs when writing the progress report. Distinguish completed experiments from planned work and software-only validation.

## 9. Individual Commands and Troubleshooting

### Run a Single Condition

Load the shared environment variables first:

```bash
source scripts/task3_env.sh
```

Then run the required condition:

```bash
"$TASK3_PY" run_baselines.py --method b0 --run-dir results/baselines
"$TASK3_PY" run_baselines.py --method b1_oracle --run-dir results/baselines
"$TASK3_PY" run_baselines.py --method b1_open --run-dir results/baselines
"$TASK3_PY" run_baselines.py --method b2 --run-dir results/baselines
```

### Use a New Experiment Directory

The shell shortcut `full` uses `results/baselines`.

For changed settings, use a new directory and run the Python entry points explicitly:

```bash
source scripts/task3_env.sh

"$TASK3_PY" run_baselines.py --run-dir results/experiment_v2

"$TASK3_PY" run_bm25.py \
  --unit page \
  --regime oracle-document \
  --output-dir results/experiment_v2/retrieval/oracle-document

"$TASK3_PY" run_bm25.py \
  --unit page \
  --regime open-corpus \
  --output-dir results/experiment_v2/retrieval/open-corpus

"$TASK3_PY" evaluate_baselines.py --run-dir results/experiment_v2
"$TASK3_PY" summarize_baselines.py --run-dir results/experiment_v2
```

The retrieval commands above assume the default `page` unit. If the experiment changes the retrieval unit, use the same unit consistently in generation and retrieval evaluation.

To add judge evaluation for this directory:

```bash
"$TASK3_PY" evaluate_baselines.py --run-dir results/experiment_v2 --judge
"$TASK3_PY" summarize_baselines.py --run-dir results/experiment_v2
```

### Common Issues

- **CUDA unavailable:** Verify that the process is running inside a GPU allocation and that the installed PyTorch build supports CUDA.
- **Missing Python module:** Use the project `.venv` and rerun setup. If `TASK3_PYTHON` is set, confirm that it points to the intended interpreter.
- **Download failure:** Rerun `prepare` on a network-enabled node. Keep `HF_HOME` consistent between preparation and inference.
- **Fingerprint mismatch:** Restore the original experimental inputs or use a new run directory. Do not edit checkpoint hashes.
- **Generation failure:** The runner records the failure and stops. Resolve the cause and rerun the same command. Failures are not counted as abstentions.
- **`finish_reason=length`:** The answer reached the output-token limit. Inspect affected examples. If the limit changes, apply the same setting to all conditions and rerun them.
- **Missing files in a strict summary:** Confirm that all four generation conditions, both retrieval evaluations, and the required answer evaluations have finished.
- **Incomplete smoke summary:** Expected for the small test subset. Use `--allow-incomplete` only for development runs.

Do not remove missing questions, fabricate abstentions, or copy reference answers to make a run appear complete.

### Run Offline Tests

```bash
bash scripts/task3.sh test
```

Test stubs validate software behavior. They are not actual Qwen model outputs or benchmark results.

## 10. Implementation and Reporting Notes

The baseline extension adds:

- `baseline_model.py`
- `run_baselines.py`
- `prepare_baselines.py`
- `evaluate_baselines.py`
- `summarize_baselines.py`
- Baseline configuration and model-lock files
- Setup, execution, calibration, and Slurm scripts
- Task 3 dependencies and tests

Changes to the existing answer evaluation code are concentrated in:

- `evaluation/answer/cli.py`: population selection, GPU options, and handling of stale judge reports.
- `evaluation/answer/judge_backends.py`: device/dtype configuration and context-length checks.
- `evaluation/answer/run_llm_judge.py`: device/dtype-aware checkpoint fingerprints.

The processed manuals, benchmark questions, corpus loader, BM25 implementation, and retrieval scorer are retained.

B0 is allowed to use the model's existing knowledge. B1 and B2 use the same grounded-answer instructions and must answer from the supplied context. All conditions receive the target device name.

Document this necessary prompt difference in the report; the prompts are not identical across B0 and the grounded conditions.

For B1, the final selected page may be truncated to fit the shared context budget. Source identifiers and the actual supplied context are saved in prediction metadata. B2 requires complete gold-page context.

Development validation is documented in `validation/VALIDATION.md`. Actual generation speed, GPU memory requirements, answer quality, and judge behavior must be assessed through real GPU runs.

### API References

- [Qwen3-8B model card](https://huggingface.co/Qwen/Qwen3-8B)
- [Transformers Qwen3 documentation](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/qwen3)
- [Qwen quickstart](https://qwen.readthedocs.io/en/stable/getting_started/quickstart.html)
