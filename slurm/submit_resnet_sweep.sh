#!/usr/bin/env bash
# Submit the ResNet-18 grid: 2 training conditions x 4 augmentations x seeds (default 0 1 2) = 24 jobs.
# Usage: bash slurm/submit_resnet_sweep.sh [seeds...]   e.g.  bash slurm/submit_resnet_sweep.sh 0
# Finished runs are skipped by train_resnet.py; interrupted runs resume from last.pt when resubmitted.
set -euo pipefail
cd "${PROJECT_ROOT:-/home/abdulbasitmohammed01/projects/final_dl}"
export CONDA_EXE="${CONDA_EXE:-$HOME/miniconda3/bin/conda}"
M=data/manifests
declare -A CONDITIONS=(
    [biased]=$M/genimage_sd14_seed42_min224_rgb
    [debiased]=$M/genimage_sd14_seed42_fakejpeg_q96_444_min224_rgb
)
SEEDS=("${@:-0 1 2}")
for seed in ${SEEDS[@]}; do
  for condition in biased debiased; do
    for augment in none jpeg blur_resize_noise all; do
      out=runs/resnet18/${condition}_${augment}_s${seed}
      if [[ -f $out/final_metrics.json ]]; then echo "done: $out"; continue; fi
      sbatch --job-name="r18-${condition:0:1}-${augment}-s${seed}" slurm/train.sbatch \
        python scripts/train_resnet.py --train-manifests "${CONDITIONS[$condition]}" \
        --augment "$augment" --seed "$seed" --output "$out" \
        --eval test_orig=$M/genimage_sd14_seed42_min224_rgb:test \
        --eval test_fakejpeg=$M/genimage_sd14_seed42_fakejpeg_q96_444_min224_rgb:test
    done
  done
done
