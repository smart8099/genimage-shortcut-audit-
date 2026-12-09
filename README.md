# Robustness or Shortcut Removal? Disentangling Augmentation Gains in AI-Generated Image Detection

Course project for CSCI 6379 Intro to Deep Learning (Fall 2026, UTRGV).
Authors: Aliyah Oyekade and Abdul Basit Mohammed.

<p align="center"><img src="assets/introduction_teaser_diagram.png" width="900" alt="Overview: the JPEG-vs-PNG shortcut in GenImage, our re-encoding intervention, and how augmentation gains are separated into shortcut removal and genuine robustness"></p>

## The problem

Detectors of AI-generated images are usually trained with JPEG, blur, resize and noise augmentations, and the robustness gains they bring are taken at face value.

On **GenImage**, one of the most widely used benchmarks, there is a catch: every real image is an ImageNet **JPEG**, and every generated image is a lossless **PNG**. JPEG compression leaves block and quantization traces that PNG files lack. A detector can therefore learn "compressed means real" instead of learning what generated images look like, which is a *shortcut*.

This casts doubt on augmentation results measured on such data. JPEG augmentation compresses images of *both* classes, so it erases the very cue a biased detector relies on. An observed robustness gain could be:

- **genuine robustness**: the detector really copes better with compressed images, or
- **shortcut removal**: the augmentation just stopped the detector from reading the file format.

**Research questions**

- **RQ1:** How much of the benefit of JPEG augmentation is shortcut removal, and how much is genuine robustness?
- **RQ2:** Once the shortcut is removed, do blur, resize and noise augmentations still help?
- **RQ3:** Do detectors built on frozen foundation models (CLIP, DINOv2) also rely on the shortcut, including on unseen generators?

## Approach

### 1. Audit GenImage and build a controlled dataset

<p align="center"><img src="assets/dataset_audit_diagram.png" width="900" alt="Dataset audit, filtering, JPEG encoder matching, and the biased and JPEG-controlled training sets"></p>

We use the Stable Diffusion v1.4 subset of GenImage: 336,000 images, about 168,000 real and 168,000 generated.

**Audit.** We decoded every image and recorded its format, size, color mode, file size and hash. Three properties each separate the classes perfectly:

| Property | Real (ImageNet) | Generated (SD v1.4) | Our fix | Real images removed |
|---|---|---|---|---|
| File format | 100% JPEG | 100% PNG | debiased set only: re-save generated images as JPEG | 0 |
| Image size | varied | all 512×512 | keep images with both sides ≥ 224 px; random 224×224 crop, **never resize** | 12,806 |
| Color mode | 2,647 grayscale, 4 CMYK | all RGB | drop non-RGB images | 2,471 |

Size matters because resizing every image to 224×224 scales all generated images by the same factor but real images by many different ones, which leaves class-dependent interpolation traces. That is why we crop instead.

**Cleaning.** We removed 3 empty generated files, 17 real training images identical to test images, and 103 duplicate real images. No hash appears in more than one split.

**JPEG encoder matching.** A JPEG file stores its quantization tables but not its quality setting. Matching the tables against libjpeg's tables for every quality from 1 to 100 shows that:

- 69% of the real JPEGs were saved at **quality 96**;
- 78% use **4:4:4 chroma subsampling**.

Pillow defaults to 4:2:0 subsampling, so a naive conversion would swap the format shortcut for a subsampling shortcut. We therefore re-encode each generated PNG once, at **Q96 with 4:4:4**. Real images are never recompressed.

**Two training conditions.** Both apply the same filters, so they contain **exactly the same images** and differ only in how the generated images are stored:

- **Biased:** real JPEG + generated PNG (the original format)
- **Debiased / JPEG-controlled:** real JPEG + generated JPEG (Q96, 4:4:4)

| Split | Real | Generated | Use |
|---|---|---|---|
| Train | 132,113 | 145,797 | training (90% of GenImage's train folder, stratified, fixed seed) |
| Dev | 14,707 | 16,200 | early stopping and model selection (10%) |
| Test | 5,783 | 6,000 | GenImage's validation folder; final evaluation only |

### 2. Train 72 detectors

<p align="center"><img src="assets/overall_experimental_framework.png" width="900" alt="Experimental framework: two datasets, four augmentation strategies, three model families, 72 detectors, in-domain and cross-generator evaluation"></p>

Every combination of **2 conditions × 4 augmentation settings × 3 model families × 3 seeds (0, 1, 2)**:

**Model families**

- **ResNet-18**: ImageNet-pretrained, single-logit head, fine-tuned end to end with binary cross-entropy. AdamW (lr 1e-4), cosine schedule, batch size 128, bf16, up to 10 epochs, early stopping on dev loss.
- **CLIP ViT-L/14 probe**: logistic regression on the frozen 768-d image embedding (in the style of UnivFD).
- **DINOv2 ViT-L/14 probe**: logistic regression on the frozen 1024-d CLS token.

**Augmentation settings.** Following Wang et al. (2020), each operation is applied with probability 0.5, in random order, to both classes:

| Setting | Operations |
|---|---|
| none | random 224 crop only |
| JPEG | JPEG at a random quality in [30, 100] |
| blur+resize+noise | Gaussian blur σ ∈ [0, 3]; downscale to 50–100% and back; Gaussian noise σ ≤ 10 |
| all | all four operations |

### 3. Evaluate under distortions, unseen generators, and both formats

- **In-domain robustness:** the SD v1.4 test set, clean and under 8 fixed distortions: JPEG Q95, Q75 and Q50; WebP Q75 (a codec never seen in training); blur σ = 1 and σ = 2; resize to ½ and back; noise σ = 5.
- **Cross-generator:** the test sets of 7 unseen generators: BigGAN, ADM, GLIDE, VQDM, Wukong, SD v1.5 and Midjourney.
- **Direct shortcut test:** every test set is scored twice, with the generated images as PNG and re-saved as JPEG Q96 4:4:4. A detector that relies on the format loses accuracy when only the format changes.

**Metrics.** We report balanced accuracy at the fixed threshold 0.5, as mean ± std over 3 seeds. We also give 95% stratified bootstrap confidence intervals over test images (2,000 resamples, paired across models).

**Shortcut fraction.** For an augmentation and a test condition, let Δ_c be its gain in balanced accuracy over no augmentation when trained on condition c. Then

```
SF = 1 − Δ_debiased / Δ_biased
```

- **SF ≈ 1:** the gain disappears once the shortcut is removed, so it was shortcut removal.
- **SF ≈ 0:** the gain survives, so it is genuine robustness.

SF is reported only when Δ_biased ≥ 2 points.

## Results

**Does the shortcut exist?** These numbers are balanced accuracy on the SD v1.4 test set with no augmentation, when only the generated images' format changes:

| Detector | Generated as PNG | Generated as JPEG | Change |
|---|---|---|---|
| ResNet-18, biased | 0.999 | 0.990 | −0.90 ± 0.07 pp |
| ResNet-18, debiased | 0.999 | 0.999 | −0.01 ± 0.02 pp |
| CLIP probe, biased | 0.997 | 0.895 | **−10.2 ± 0.3 pp** |
| CLIP probe, debiased | 0.980 | 0.990 | +1.0 ± 0.1 pp |
| DINOv2 probe, biased | 0.940 | 0.924 | −1.6 ± 0.1 pp |

**RQ1, JPEG augmentation (ResNet-18):**

| Test condition | Gain, biased | Gain, debiased | SF |
|---|---|---|---|
| JPEG Q95 (mild) | +3.1 pp | +0.1 pp | **0.96**: shortcut removal |
| JPEG Q75 | +37.8 pp | +34.4 pp | 0.09 |
| JPEG Q50 (strong) | +46.9 pp | +46.5 pp | **0.01**: genuine robustness |
| WebP Q75 | +17.0 pp | +16.1 pp | 0.05 |

**Answers**

- **RQ1:** JPEG augmentation's large gains under strong compression are genuine robustness. Only its small gain under mild compression is shortcut removal.
- **RQ2:** On debiased data, blur+resize+noise still raises ResNet-18 from 0.87–0.94 to ≥ 0.99 under those distortions. Only combining all four augmentations is robust to every test condition.
- **RQ3:** A frozen CLIP probe relies strongly on the format, and the reliance carries over to unseen generators: its mean accuracy drops from 0.896 to 0.725 when the same generated images are saved as JPEG. DINOv2 is largely unaffected. A debiased CLIP probe trained with JPEG augmentation gives the best format-independent result (0.867).

**Takeaway:** robustness claims made on format-biased benchmarks should be checked on format-controlled test sets. All numbers, with confidence intervals, are in `reports/stats/`.

## Repository layout

| Path | Contents |
|---|---|
| `scripts/` | Data pipeline, training, evaluation, statistics and figures (see below) |
| `reports/stats/` | Bootstrap CIs and seed spreads behind every table (CSV) |
| `reports/cross_generator/` | Per-generator results (CSV) |
| `reports/figures/` | Result figures (PNG/PDF) |
| `assets/` | Diagrams used in this README |
| `DATASET_SETUP.md` | Detailed cluster setup for downloading GenImage |

## Reproducing

Data and trained runs are not in the repository (about 100 GB); the scripts rebuild them. Run the commands from the repository root on a machine with a CUDA GPU. We ran each step as a separate job on a Slurm cluster.

```bash
pip install -r requirements.txt
```

### 1. Data

See `DATASET_SETUP.md`. The scripts used are:

- `download_genimage.py`: download and verify GenImage.
- `audit_genimage.py`, `audit_jpeg.py`: audit format, size, color mode, hashes and JPEG quantization tables.
- `build_manifests.py`, `filter_manifests.py`: build the splits and apply the size and color filters.
- `convert_fakes_jpeg.py`: build the debiased (generated → JPEG Q96 4:4:4) set.
- `prepare_generator.sh`: prepare each unseen-generator test set.

### 2. ResNet-18, 24 runs

Run once for each condition (biased or debiased manifest), augmentation (`none`, `jpeg`, `blur_resize_noise`, `all`) and seed (0, 1, 2):

```bash
M=data/manifests
python scripts/train_resnet.py --train-manifests $M/genimage_sd14_seed42_min224_rgb \
       --augment jpeg --seed 0 --output runs/resnet18/biased_jpeg_s0 \
       --eval test_orig=$M/genimage_sd14_seed42_min224_rgb:test \
       --eval test_fakejpeg=$M/genimage_sd14_seed42_fakejpeg_q96_444_min224_rgb:test
```

The debiased manifest is `$M/genimage_sd14_seed42_fakejpeg_q96_444_min224_rgb`.

### 3. CLIP and DINOv2 linear probes, 48 runs

First extract frozen features for each condition, augmentation and seed, then train the probes:

```bash
python scripts/extract_features.py --split dev  --manifests $M/genimage_sd14_seed42_min224_rgb --output runs/features/dev/biased
python scripts/extract_features.py --split test --distortions all --output runs/features/test
python scripts/extract_features.py --split train --manifests $M/genimage_sd14_seed42_min224_rgb \
       --augment jpeg --seed 0 --output runs/features/train/biased_jpeg_s0
python scripts/train_probe.py --backbone clip
python scripts/train_probe.py --backbone dinov2
```

### 4. Robustness evaluation

```bash
python scripts/eval_distortions.py --runs runs/resnet18/*_s* --distortions all \
       --test adm=data/manifests/genimage_adm_test   # repeat --test for each unseen generator
```

### 5. Statistics

These commands produce the numbers in the report:

```bash
python scripts/summarize_results.py --runs-root runs/resnet18 --metric balanced_acc
python scripts/bootstrap_ci.py --families resnet18=runs/resnet18 clip=runs/probe_clip dinov2=runs/probe_dinov2 \
       --out reports/stats --bootstrap 2000 --seed 0
```

### 6. Figures

These run locally and read `reports/stats/`:

```bash
python scripts/make_figures.py --stats reports/stats --out reports/figures
python scripts/make_method_diagram.py reports/figures/fig0_method.png
```

Seeds: 0, 1, 2. Hardware: NVIDIA A100 and L40S. A ResNet-18 run takes about 4 h.

## Data and license

GenImage (https://github.com/GenImage-Dataset/GenImage) is used under its academic, non-commercial terms. Its real images come from ImageNet. The repository contains no dataset; the diagrams show a few example images from it for illustration.
