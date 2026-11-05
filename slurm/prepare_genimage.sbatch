#!/usr/bin/env bash
#SBATCH --job-name=genimage-data
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=logs/genimage-data-%j.log
#SBATCH --error=logs/genimage-data-%j.err
set -euo pipefail
export PROJECT_ROOT="${PROJECT_ROOT:-/home/abdulbasitmohammed01/projects/final_dl}"
cd "$PROJECT_ROOT"
# Add site-specific module load commands here if Conda or 7-Zip requires them.
CONDA_COMMAND="${CONDA_EXE:-conda}"
if ! command -v "$CONDA_COMMAND" >/dev/null 2>&1; then
    echo 'Conda is unavailable. Export CONDA_EXE before sbatch or load your Conda module here.' >&2
    exit 1
fi
"$CONDA_COMMAND" run --no-capture-output -n "${DATA_CONDA_ENV:-final_dl}" bash scripts/prepare_genimage.sh
