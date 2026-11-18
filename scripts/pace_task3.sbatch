#!/usr/bin/env bash
# Supply the account, partition, GPU type and any QoS at submission time.
#SBATCH --job-name=manualqa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=task3-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the task3_baselines project root}"
stage="${1:-smoke}"
nvidia-smi
bash scripts/task3.sh "$stage"
