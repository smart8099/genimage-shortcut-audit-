#!/usr/bin/env bash
# GPU job. Usage: sbatch slurm/train.sbatch python scripts/train_resnet.py [args...]
#SBATCH --job-name=resnet18
#SBATCH --partition=sxmq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.log
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
export PROJECT_ROOT="${PROJECT_ROOT:-/home/abdulbasitmohammed01/projects/final_dl}"
cd "$PROJECT_ROOT"
CONDA_COMMAND="${CONDA_EXE:-conda}"
command -v "$CONDA_COMMAND" >/dev/null 2>&1 || { echo 'Export CONDA_EXE before sbatch.' >&2; exit 1; }
[[ $# -gt 0 ]] || { echo 'Pass the command to run.' >&2; exit 2; }
echo "Job $SLURM_JOB_ID on $(hostname), GPU ${CUDA_VISIBLE_DEVICES:-none}, $SLURM_CPUS_PER_TASK CPUs: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$CONDA_COMMAND" run --no-capture-output -n "${DATA_CONDA_ENV:-final_dl}" "$@"
