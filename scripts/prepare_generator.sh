#!/usr/bin/env bash
# Prepare one unseen-generator TEST set: download its archive, extract only val/, build manifests in the
# original and fake->JPEG Q96 4:4:4 conditions, then delete the archive parts (only val/ is kept).
# Run inside the final_dl env (slurm/data_job.sbatch does this):
#   sbatch --job-name=gen-ADM slurm/data_job.sbatch bash scripts/prepare_generator.sh ADM adm
set -euo pipefail
SUBSET="$1"   # folder name on the mirror, e.g. ADM, BigGAN, glide, Midjourney, VQDM, wukong, stable_diffusion_v_1_5
NAME="$2"     # short lowercase name used in paths, e.g. adm
cd "${PROJECT_ROOT:-$HOME/projects/final_dl}"
export HF_HOME="$PWD/data/hf_cache" HF_HUB_DISABLE_TELEMETRY=1
SZ="$(command -v 7zz || command -v 7z)"
ARCH=data/archives/genimage
RAW=data/raw/genimage_$NAME
MAN=data/manifests/genimage_${NAME}_test
MAN_JPG=data/manifests/genimage_${NAME}_test_fakejpeg_q96_444
mkdir -p "$ARCH" "$RAW" reports

if [[ -f $MAN_JPG/summary.json ]]; then echo "$NAME already prepared"; exit 0; fi

if [[ ! -f $ARCH/download_manifest_$SUBSET.json ]]; then
  python scripts/download_genimage.py --destination "$ARCH" --subset "$SUBSET"
fi
python scripts/download_genimage.py --destination "$ARCH" --subset "$SUBSET" --verify-only
ZIP=$(ls "$ARCH/$SUBSET"/*.zip)

# Top-level folder inside the archive, and the number of files under its val/ (for a completeness check).
"$SZ" l -ba -slt "$ZIP" > "reports/listing_$NAME.txt"
# (grep -m1 reads the file itself; "sed | head" would SIGPIPE and abort under pipefail)
TOP=$(grep -m1 '^Path = .*/val/' "reports/listing_$NAME.txt" | sed 's|^Path = \(.*\)/val/.*|\1|')
[[ -n $TOP ]] || { echo "No val/ folder found in $ZIP" >&2; exit 1; }
EXPECTED=$(awk -v top="$TOP/val/" '/^Path = /{p=substr($0,8)} /^Folder = -/{if (index(p, top)==1) n++} END{print n+0}' "reports/listing_$NAME.txt")
echo "Archive top folder: $TOP; $EXPECTED files under val/"
"$SZ" x -y -aoa "$ZIP" "-o$RAW" "-ir!$TOP/val/*"
FOUND=$(find "$RAW/$TOP/val" -type f | wc -l)
echo "Extracted $FOUND / $EXPECTED val files"
[[ $FOUND -eq $EXPECTED ]] || { echo 'Extraction incomplete; archive kept' >&2; exit 1; }

[[ -f $MAN/summary.json ]] || python scripts/build_test_manifest.py --root "$RAW" --output "$MAN" --exclude-hashes reports/genimage_sd14/images.csv
python scripts/convert_fakes_jpeg.py --manifests "$MAN" --output-root "data/derived/genimage_${NAME}_fakejpeg_q96_444" \
  --output-manifests "$MAN_JPG" --quality 96 --subsampling 4:4:4

# Only val/ is needed; the archive is reproducible from the pinned, checksummed mirror.
rm -f "$ARCH/$SUBSET"/*.z[0-9][0-9] "$ZIP"
echo "Done $NAME; archive deleted"
