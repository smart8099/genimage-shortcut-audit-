#!/usr/bin/env bash
# Generic CPU-only data job. Usage: sbatch slurm/data_job.sbatch python scripts/<script>.py [args...]
#SBATCH --job-name=genimage-step
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.log
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
export PROJECT_ROOT="${PROJECT_ROOT:-/home/abdulbasitmohammed01/projects/final_dl}"
cd "$PROJECT_ROOT"
CONDA_COMMAND="${CONDA_EXE:-conda}"
if ! command -v "$CONDA_COMMAND" >/dev/null 2>&1; then
    echo 'Conda is unavailable. Export CONDA_EXE before sbatch or load your Conda module here.' >&2
    exit 1
fi
if [[ $# -eq 0 ]]; then
    echo 'Pass the command to run, e.g. python scripts/audit_jpeg.py ...' >&2
    exit 2
fi
echo "Job $SLURM_JOB_ID on $(hostname) with $SLURM_CPUS_PER_TASK CPUs: $*"
"$CONDA_COMMAND" run --no-capture-output -n "${DATA_CONDA_ENV:-final_dl}" "$@"
