#!/usr/bin/env bash
# Run one M2/M4 stage on a Slurm cluster such as PACE ICE. Supply the account,
# partition, GPU type and any QoS at submission time, as pace_task3.sbatch does:
#
#   sbatch -A <account> -p <partition> --gres=gpu:H100:1 \
#          scripts/pace_m2_m4.sbatch retrieval
#
# Run `bash scripts/m2_m4.sh prepare` on a node with network access first; the
# compute node reads the cached checkpoints from HF_HOME.
#
# The GPU-free stages (prepare, retrieval, evaluate, report, confusion) run
# without --gres, though retrieval is much faster with one. generate, calibrate
# and judge need a GPU with at least 24 GB: Qwen3-8B is loaded in BF16.
#SBATCH --job-name=manualqa-m2m4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=m2m4-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the project root}"
stage="${1:?Give a stage: prepare, retrieval, generate, evaluate, calibrate,
judge, report, confusion or full}"
case "$stage" in
  generate|calibrate|judge|full)
    nvidia-smi
    ;;
esac
bash scripts/m2_m4.sh "$stage"
