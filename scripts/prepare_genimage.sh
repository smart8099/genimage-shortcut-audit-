#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/home/abdulbasitmohammed01/projects/final_dl}"
cd "$PROJECT_ROOT"
# Run inside the final_dl Conda environment (the Slurm wrapper handles this).
export HF_HOME="$PROJECT_ROOT/data/hf_cache"
export HF_HUB_DISABLE_TELEMETRY=1
mkdir -p data/archives/genimage data/raw/genimage_sd14 reports logs
SEVENZIP="$(command -v 7zz || command -v 7z || true)"
if [[ -z "$SEVENZIP" ]]; then
    echo 'Load a 7-Zip module (7zz or 7z) before running this script.' >&2
    exit 1
fi
if [[ "${SKIP_DOWNLOAD:-0}" == "1" ]]; then
    python scripts/download_genimage.py --destination data/archives/genimage --verify-only
else
    python scripts/download_genimage.py --destination data/archives/genimage
fi
ARCHIVE="$PROJECT_ROOT/data/archives/genimage/stable_diffusion_v_1_4/imagenet_ai_0419_sdv4.zip"
"$SEVENZIP" t "$ARCHIVE"
# Re-extraction overwrites only this dataset's extracted files, allowing recovery after interruption.
"$SEVENZIP" x -y -aoa "$ARCHIVE" "-o$PROJECT_ROOT/data/raw/genimage_sd14"
python scripts/audit_genimage.py --root data/raw/genimage_sd14 --output reports/genimage_sd14
