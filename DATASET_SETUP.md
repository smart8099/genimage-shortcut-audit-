# GenImage SD v1.4 on Slurm

Project directory: `/home/abdulbasitmohammed01/projects/final_dl`.

This first stage downloads SD v1.4, tests and extracts its split archive, and audits the original images. It does not train a model or create JPEG-converted copies yet.

## Source and storage

- Original project: https://github.com/GenImage-Dataset/GenImage
- Official Google Drive: https://drive.google.com/drive/folders/1jGt10bwTbhEZuGXLyvrCuxOI0cBqQ1FS
- Scripted download uses a third-party mirror: https://huggingface.co/datasets/ENSTA-U2IS/GenImage/tree/main/stable_diffusion_v_1_4
- Pinned mirror revision: `e0e56803752d519fde43af038314db5e84bcfa8f`.
- 29 `.zNN` volumes plus one `.zip` file, approximately 96.4 GB compressed. All 30 parts are required. The script compares file sizes and SHA256 against mirror metadata. This verifies transfer integrity, not equivalence to an independently verified official copy.
- Budget roughly 250–300 GB initially for archives, extracted images, and headroom. This is a planning estimate, not a measured extraction size. Later converted copies require more space. `df` reports filesystem capacity, not necessarily your user quota.
- Follow the original GenImage terms (academic/noncommercial, CC BY-NC-SA 4.0 plus dataset terms). The mirror's Apache metadata differs from the original dataset license: https://github.com/GenImage-Dataset/GenImage/blob/main/License

## Setup on the cluster

Copy `scripts/`, `slurm/`, `requirements-data.txt`, and this guide into the project directory using your existing file-transfer method. Then run:

```bash
mkdir -p /home/abdulbasitmohammed01/projects/final_dl
cd /home/abdulbasitmohammed01/projects/final_dl
mkdir -p logs reports data/archives data/raw
conda create -n final_dl python=3.11 pip -y
conda activate final_dl
python -m pip install -r requirements-data.txt
python -m pip freeze > reports/data-environment.txt
df -h .
quota -s
command -v 7zz || command -v 7z
python scripts/download_genimage.py --destination data/archives/genimage --plan
```

Load your cluster's Conda module first if necessary. `quota` may be unavailable; use your site's quota command if so. Load a module providing `7zz` or `7z` if neither command is found. Do not concatenate the split files or extract each part separately.

Submit from the project directory, after creating `logs`:

```bash
export CONDA_EXE="$(conda info --base)/bin/conda"
sbatch slurm/prepare_genimage.sbatch
squeue -u "$USER"
```

The Slurm wrapper uses `conda run --no-capture-output -n final_dl`, so it does not depend on shell activation inside the batch job. To use another existing environment, install the requirements there and export `DATA_CONDA_ENV` with its name before submission. `CONDA_EXE` must point to a Conda executable accessible on compute nodes.

The job needs no GPU. It uses your default account and partition. If Slurm requires explicit choices, pass your existing values as `sbatch --account=... --partition=... slurm/prepare_genimage.sbatch`. The requested 24 hours is adjustable to your partition limits.

Compute nodes need outbound internet for downloading. If they lack it, run the downloader on the cluster's permitted transfer node first:

```bash
conda activate final_dl
export HF_HOME="$PWD/data/hf_cache"
python scripts/download_genimage.py --destination data/archives/genimage
```

Then submit the job with offline mode so it reuses the completed local download:

```bash
SKIP_DOWNLOAD=1 sbatch --export=ALL slurm/prepare_genimage.sbatch
```

Offline mode verifies local files against the saved manifest before extraction. It needs no network.

Interrupted downloads can be rerun with the same destination. The job retains archives and re-extracts if rerun. Do not run two preparation jobs concurrently against the same paths.

## Outputs

- `data/archives/genimage/download_manifest.json`: source revision, file sizes, SHA256.
- `data/raw/genimage_sd14/`: unmodified extracted images, preserving archive nesting.
- `reports/genimage_sd14/images.csv`: relative path, original split, class, numeric label, actual format, dimensions, mode, size, SHA256.
- `reports/genimage_sd14/audit.json`: counts, format and dimension distributions, errors, exact duplicates, train/val overlap, conflicting labels.
- `logs/genimage-data-JOBID.log` and `.err`: Slurm logs.

Labels are real (`nature`) = 0 and generated (`ai`) = 1. Hashing detects byte-identical duplicates only. A failed audit preserves its reports for inspection. Unreadable files and duplicates (within or across splits) are reported as warnings and handled by `build_manifests.py`; only label conflicts or an empty class cause a nonzero exit.

Next, inspect the audit before selecting a pilot subset and splitting source `train` into training and development validation. Reserve source `val` for final testing. Keep the same selected IDs and splits in the original and fake-to-JPEG-Q96 conditions. Conversion at Q96 is a bias-mitigation experiment, not proof of a fully unbiased dataset. Additional generator test sets and Synthbuster/RAISE-1k are a later stage.

## Build cleaned manifests after the audit

Run this in the project directory with your existing environment activated:

```bash
python scripts/build_manifests.py --audit-dir reports/genimage_sd14 --output data/manifests/genimage_sd14_seed42 --seed 42 --dev-fraction 0.10
```

This uses only the saved audit files and needs no GPU, extra Python packages, or image rescan. It excludes unreadable files, removes all training images with a hash present in source `val`, and keeps the lexicographically first path for each remaining training hash. It creates a deterministic 90/10 train/dev split separately for each binary label. Original source `val` remains the test set, including any duplicates within that set, which are counted in the summary. This preserves the original test membership; later evaluation should also consider unique-image metrics if test duplicates exist.

Outputs are `train.csv`, `dev.csv`, `test.csv`, `excluded.csv`, and `summary.json`. Image paths are relative to `dataset_root` in the summary. Each image manifest retains the original audit columns and adds the final `split`. The summary records input/output checksums, script checksum, seed, counts, and exclusion reasons. Conflicting labels abort the script. Existing output directories are not overwritten; choose a new directory for a new split version.

Use these manifests, rather than directory scans, when training. Use the same IDs for the original and JPEG-Q96 conditions. Final experiment seeds should vary model training while keeping these data splits fixed.

## Status (2026-11-05)

| Step | Result |
|---|---|
| Download (job 144367) | 30/30 parts SHA256-verified, 96.41 GB, mirror revision `e0e5680…` |
| Archive test + extraction | 7-Zip OK; 336,000 files |
| Image audit | 162,000 / 161,997 / 6,000 / 6,000 decoded (train real / train AI / test real / test AI) |
| Unreadable | 3 AI files are 0 bytes in the original archive: `train/ai/033_sdv4_00134/00137/00152.png` |
| Duplicates | 17 real train images identical to test images; 103 duplicate real train images (ImageNet cross-class duplicates); no label conflicts |
| Manifests `genimage_sd14_seed42` | train 145,692 / 145,797, dev 16,188 / 16,200, test 6,000 / 6,000 (real / AI) |

The audit's nonzero exit in job 144367 came from the 3 empty files and 17 overlaps, both expected and handled.

## Bias facts from the audit

- Format: all real images are JPEG, all AI images PNG.
- Size: all AI images are 512×512; only 4 of 168,000 real images are. 8.5% of reals have a side < 224.
- Colour mode: 2,647 real images are grayscale and 4 CMYK; every AI image is RGB.
- Real JPEG encoding (`python scripts/audit_jpeg.py`, report in `reports/genimage_sd14_seed42_jpeg/`): about 69% match the standard quality-96 tables, 78% use 4:4:4 chroma subsampling, and 66% are both. Remaining qualities range from 75 to 99; 46 files use non-standard tables.

## Debiased condition: AI images → JPEG Q96, 4:4:4

```bash
export CONDA_EXE=~/miniconda3/bin/conda
sbatch --job-name=fake2jpeg --partition=sxmq --cpus-per-task=32 --time=04:00:00 slurm/data_job.sbatch \
  python scripts/convert_fakes_jpeg.py --manifests data/manifests/genimage_sd14_seed42 \
  --output-root data/derived/genimage_sd14_fakejpeg_q96_444 \
  --output-manifests data/manifests/genimage_sd14_seed42_fakejpeg_q96_444 --quality 96 --subsampling 4:4:4
```

Subsampling is set explicitly: Pillow's default at Q96 is 4:2:0, which would differ from most real images and add a new shortcut. All AI images in train, dev **and test** are converted, so the test set exists in both forms (the "fakes as JPEG" test is the direct shortcut check). Real images are symlinked, so the derived tree has the same layout. The job can be resumed; finished files are skipped.

## Size and colour-mode filter (both conditions)

```bash
python scripts/filter_manifests.py --manifests data/manifests/genimage_sd14_seed42 --output data/manifests/genimage_sd14_seed42_min224_rgb
python scripts/filter_manifests.py --manifests data/manifests/genimage_sd14_seed42_fakejpeg_q96_444 --output data/manifests/genimage_sd14_seed42_fakejpeg_q96_444_min224_rgb
```

This removes real images with a side < 224 or a non-RGB mode, so the same image IDs are removed in both conditions. Train with a fixed 224 crop and **no resize** (`scripts/genimage_data.py`): resizing would add interpolation traces almost only to real images. Removing these images leaves the classes slightly imbalanced, so report balanced accuracy. Use the two `_min224_rgb` manifest sets for the main experiments.

## Other generators (later stage)

Mirror sizes (compressed): ADM 38.8 GB, BigGAN 24.2, glide 32.3, VQDM 38.2, wukong 97.2, SD v1.5 98.5, Midjourney 227.5 (about 557 GB in total). Only their `val` folders are needed. Download each archive in full, extract only `*/val/*` with 7-Zip, audit, and delete the archive. Evaluate each set as-is and with its AI images converted to JPEG Q96 4:4:4.

## Training: ResNet-18

- `scripts/train_resnet.py` fine-tunes an ImageNet-pretrained ResNet-18 (AdamW 1e-4, cosine schedule, batch 128, bf16, up to 10 epochs, early stopping on dev loss).
- Each run evaluates its best checkpoint on both test versions (original fakes and fakes as JPEG Q96). It saves `final_metrics.json`, `history.jsonl` and per-image `predictions_*.csv` for bootstrap confidence intervals.
- Augmentations live in `scripts/genimage_data.py`. Each is applied after the crop with p=0.5, the same way for both classes, and none changes the image size:
  - `jpeg`: quality 30–100
  - `blur`: σ 0–3
  - `resize`: down 0.5–1.0× and back up
  - `noise`: σ 0–10
- Runs resume from `last.pt` when resubmitted and are skipped once finished.

```bash
bash slurm/submit_resnet_sweep.sh 0      # 8 runs for seed 0 (biased/debiased x 4 augmentations)
bash slurm/submit_resnet_sweep.sh 1 2    # remaining seeds
```

Pilot runs (20k training images, 2 epochs, A100) are in `runs/pilot/`. A warm epoch runs at about 670 images/s, so a full epoch takes about 7 minutes.
