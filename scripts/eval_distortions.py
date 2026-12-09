"""Score trained detectors on the test set under fixed, deterministic distortions.

Each image is decoded and distorted ONCE per (base, distortion) and fed to every model, so one job
covers all runs. Distortions are applied after the center crop, to both classes, like training
augmentations; they never change the image size. Parameters are fixed (not sampled), so every model
sees exactly the same test pixels.

Outputs, per run directory:  robustness/<base>__<distortion>.csv   (path,label,score)
                             robustness/<base>__<distortion>.json  (metrics from metrics.summarize)
Existing outputs are skipped, so the command can be re-run after new seeds finish.

Images smaller than the 224 training crop (some unseen generators, e.g. BigGAN 128x128) are center-cropped
to min(224, side) with NO resize; batches are grouped by crop size. ResNet's global pooling accepts any size.
Extra test sets:  --test adm=data/manifests/genimage_adm_test  (default: the two SD v1.4 test sets).

    python scripts/eval_distortions.py --runs runs/resnet18/*_s0 --distortions all
"""
import argparse
import csv
import io
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageFilter
from torchvision.transforms import v2 as T

sys.path.insert(0, str(Path(__file__).resolve().parent))
from genimage_data import ManifestDataset  # noqa: E402
from metrics import summarize  # noqa: E402
from train_resnet import build_model  # noqa: E402

M = 'data/manifests'
BASES = {  # test sets: real JPEGs are identical in both; only the fakes' file format differs
    'orig': f'{M}/genimage_sd14_seed42_min224_rgb',
    'fakejpeg': f'{M}/genimage_sd14_seed42_fakejpeg_q96_444_min224_rgb',
}


def jpeg(quality, subsampling=2):
    def f(image, _):
        buffer = io.BytesIO()
        image.save(buffer, 'JPEG', quality=quality, subsampling=subsampling)
        with Image.open(buffer) as out:
            return out.convert('RGB')
    return f


def webp(quality):
    def f(image, _):
        buffer = io.BytesIO()
        image.save(buffer, 'WEBP', quality=quality)
        with Image.open(buffer) as out:
            return out.convert('RGB')
    return f


def blur(sigma):
    return lambda image, _: image.filter(ImageFilter.GaussianBlur(radius=sigma))


def resize(scale):
    def f(image, _):
        w, h = image.size
        small = image.resize((round(w * scale), round(h * scale)), Image.Resampling.BILINEAR)
        return small.resize((w, h), Image.Resampling.BILINEAR)
    return f


def noise(sigma):
    def f(image, index):  # seeded by image index: identical noise for every model and every rerun
        array = np.asarray(image, dtype=np.float32)
        array = array + np.random.default_rng(index).normal(0.0, sigma, array.shape)
        return Image.fromarray(np.clip(array + 0.5, 0, 255).astype(np.uint8))
    return f


DISTORTIONS = {
    'clean': None,
    'jpeg_q95': jpeg(95), 'jpeg_q75': jpeg(75), 'jpeg_q50': jpeg(50),
    'blur_s1': blur(1.0), 'blur_s2': blur(2.0),
    'resize_0.5': resize(0.5),
    'noise_s5': noise(5.0),
    'webp_q75': webp(75),  # never seen in training by any model
}


class DistortedTest(ManifestDataset):
    """Test split, center crop min(crop, side) without resize, then a fixed distortion. Yields the row index too."""

    def __init__(self, manifest_dir, distortion, crop=224, normalize=True):
        kwargs = {} if normalize else {'mean': (0.0, 0.0, 0.0), 'std': (1.0, 1.0, 1.0)}  # [0, 1] for backbones
        super().__init__(manifest_dir, 'test', train=False, crop=crop, **kwargs)
        with (Path(manifest_dir) / 'test.csv').open(newline='') as stream:
            self.crops = [min(crop, int(r['width']), int(r['height'])) for r in csv.DictReader(stream)]
        self.distortion = distortion

    def __getitem__(self, index):
        path, label = self.rows[index]
        with Image.open(self.root / path) as im:
            image = T.CenterCrop(self.crops[index])(im.convert('RGB'))
        if self.distortion is not None:
            image = self.distortion(image, index)
        return self.to_tensor(image), label, index


def size_batches(dataset, batch_size):
    """Batches of indices that share one crop size (needed when some images are smaller than the crop)."""
    by_size = {}
    for index, size in enumerate(dataset.crops):
        by_size.setdefault(size, []).append(index)
    return [group[i:i + batch_size] for group in by_size.values() for i in range(0, len(group), batch_size)]


def test_loader(dataset, batch_size, workers):
    return torch.utils.data.DataLoader(dataset, batch_sampler=size_batches(dataset, batch_size), num_workers=workers,
                                       pin_memory=True, prefetch_factor=4 if workers else None)


def parse_tests(specs):
    tests = dict(BASES) if not specs else {}
    for spec in specs:
        name, _, manifest = spec.partition('=')
        if not name or not manifest or '__' in name:
            raise SystemExit(f'Bad --test {spec!r}; expected NAME=MANIFEST_DIR')
        tests[name] = manifest
    return tests


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', nargs='+', type=Path, required=True)
    parser.add_argument('--test', action='append', default=[], metavar='NAME=MANIFEST_DIR',
                        help='Test sets to score (repeatable); default: the SD v1.4 orig and fakejpeg test sets')
    parser.add_argument('--distortions', nargs='+', default=['all'], help=f'any of {list(DISTORTIONS)} or "all"')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 8)))
    args = parser.parse_args()
    names = list(DISTORTIONS) if args.distortions == ['all'] else args.distortions
    unknown = set(names) - set(DISTORTIONS)
    if unknown:
        parser.error(f'unknown distortions: {sorted(unknown)}')
    runs = [r for r in args.runs if (r / 'best.pt').exists()]
    print(f'{len(runs)} runs with best.pt; skipped {len(args.runs) - len(runs)} without', flush=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = {}
    for run in runs:
        model = build_model()
        model.load_state_dict(torch.load(run / 'best.pt', map_location='cpu', weights_only=False)['model'])
        models[run] = model.to(device).to(memory_format=torch.channels_last).eval()

    tests = parse_tests(args.test)
    for base, manifest in tests.items():
        for name in names:
            tag = f'{base}__{name}'
            todo = [r for r in runs if not (r / 'robustness' / f'{tag}.json').exists()]
            if not todo:
                print(f'{tag}: all done', flush=True)
                continue
            dataset = DistortedTest(manifest, DISTORTIONS[name])
            data = test_loader(dataset, args.batch_size, args.workers)
            scores = {r: [] for r in todo}
            labels, order = [], []
            with torch.no_grad():
                for images, targets, indices in data:
                    images = images.to(device, non_blocking=True).to(memory_format=torch.channels_last)
                    labels.append(targets)
                    order.append(indices)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                        for r in todo:
                            scores[r].append(torch.sigmoid(models[r](images).squeeze(1).float()).cpu())
            order = torch.cat(order).numpy()
            batch_labels, labels = torch.cat(labels).numpy(), np.empty(len(order), dtype=int)
            labels[order] = batch_labels
            for r in todo:
                s = np.empty(len(order), dtype=np.float32)
                s[order] = torch.cat(scores[r]).numpy()
                out = r / 'robustness'
                out.mkdir(exist_ok=True)
                with (out / f'{tag}.csv').open('w', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['path', 'label', 'score'])
                    writer.writerows((p, y, f'{v:.6f}') for (p, _), y, v in zip(dataset.rows, labels, s))
                metrics = {'base': base, 'distortion': name, **summarize(labels, s)}
                (out / f'{tag}.json').write_text(json.dumps(metrics, indent=2) + '\n')
                print(f'{tag} {r.name}: auc={metrics["auc"]:.4f} bal_acc={metrics["balanced_acc"]:.4f} '
                      f'real={metrics["real_acc"]:.4f} fake={metrics["fake_acc"]:.4f}', flush=True)


if __name__ == '__main__':
    main()
