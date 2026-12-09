"""Extract frozen CLIP ViT-L/14 and DINOv2 ViT-L/14 features for linear probes (RQ3).

Images go through exactly the same pipeline as the ResNet-18 runs: no resize, 224 crop (random + the
run's augmentation for train; center crop for dev/test), test distortions from eval_distortions.py.
Each image is decoded once and fed to every backbone. One training "view" per image: the augmentation
is sampled once per image and seed, so a probe sees one augmented copy of each training image.

Features:  CLIP = projected image embedding (768-d, as in UnivFD, Ojha et al. 2023);
           DINOv2 = final-layer-norm CLS token (1024-d).

Layout written (each folder: <backbone>.npy float16, labels.npy, paths.txt, done.json):
  train:  --split train --augment A --seed S --output runs/features/train/<condition>_<A>_s<S>
  dev:    --split dev --output runs/features/dev/<condition>
  test:   --split test --test NAME=MANIFEST_DIR --distortions all --output runs/features/test
          -> runs/features/test/<NAME>__<distortion>/
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from genimage_data import AUGMENTATIONS, CLIP_MEAN, CLIP_STD, IMAGENET_MEAN, IMAGENET_STD, ManifestDataset, make_augment  # noqa: E402
from eval_distortions import DISTORTIONS, DistortedTest, parse_tests, test_loader  # noqa: E402

BACKBONES = {
    'clip': ('openai/clip-vit-large-patch14', CLIP_MEAN, CLIP_STD),
    'dinov2': ('facebook/dinov2-large', IMAGENET_MEAN, IMAGENET_STD),
}


class Frozen(torch.nn.Module):
    def __init__(self, name):
        super().__init__()
        from transformers import AutoModel, CLIPVisionModelWithProjection
        repo, mean, std = BACKBONES[name]
        self.name = name
        self.model = (CLIPVisionModelWithProjection if name == 'clip' else AutoModel).from_pretrained(repo).eval()
        self.register_buffer('mean', torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(std).view(1, 3, 1, 1))
        self.requires_grad_(False)

    @torch.no_grad()
    def forward(self, images):  # images in [0, 1]
        x = (images - self.mean) / self.std
        if self.name == 'clip':
            # interpolate_pos_encoding only matters for crops != 224 (unseen generators smaller than 224)
            return self.model(pixel_values=x, interpolate_pos_encoding=x.shape[-1] != 224).image_embeds
        return self.model(pixel_values=x).pooler_output


class Indexed(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label = self.dataset[index]
        return image, label, index


def run(models, data, n, device, out, meta):
    if (out / 'done.json').exists():
        print(f'{out}: done', flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    feats = {m.name: None for m in models}
    labels = np.empty(n, dtype=np.int64)
    started, seen = time.time(), 0
    with torch.no_grad():
        for images, targets, indices in data:
            images = images.to(device, non_blocking=True)
            idx = indices.numpy()
            labels[idx] = targets.numpy()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                for m in models:
                    f = m(images).float().cpu().numpy().astype(np.float16)
                    if feats[m.name] is None:
                        feats[m.name] = np.zeros((n, f.shape[1]), dtype=np.float16)
                    feats[m.name][idx] = f
            seen += len(idx)
            if (seen // len(idx)) % 100 == 0:
                print(f'{out.name}: {seen}/{n} {seen / (time.time() - started):.0f} img/s', flush=True)
    for name, f in feats.items():
        np.save(out / f'{name}.npy', f)
    np.save(out / 'labels.npy', labels)
    (out / 'paths.txt').write_text('\n'.join(meta['paths']) + '\n')
    info = {k: v for k, v in meta.items() if k != 'paths'}
    info.update(n=n, seconds=round(time.time() - started), backbones={m.name: BACKBONES[m.name][0] for m in models})
    (out / 'done.json').write_text(json.dumps(info, indent=2) + '\n')
    print(f'{out}: {n} images in {info["seconds"]} s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--split', choices=('train', 'dev', 'test'), required=True)
    parser.add_argument('--manifests', type=Path, help='train/dev: the training condition manifests')
    parser.add_argument('--augment', choices=AUGMENTATIONS, default='none')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--test', action='append', default=[], metavar='NAME=MANIFEST_DIR')
    parser.add_argument('--distortions', nargs='+', default=['clean'])
    parser.add_argument('--backbones', nargs='+', choices=BACKBONES, default=list(BACKBONES))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 8)))
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = [Frozen(b).to(device) for b in args.backbones]
    unit = {'mean': (0.0, 0.0, 0.0), 'std': (1.0, 1.0, 1.0)}  # tensors in [0, 1]; backbones normalize

    if args.split in ('train', 'dev'):
        if args.manifests is None:
            parser.error('--manifests is required for train/dev')
        train = args.split == 'train'
        torch.manual_seed(args.seed)
        dataset = ManifestDataset(args.manifests, args.split, train=train,
                                  augment=make_augment(args.augment) if train else None, **unit)
        generator = torch.Generator().manual_seed(args.seed)  # also seeds workers -> crops and augmentations
        data = torch.utils.data.DataLoader(Indexed(dataset), batch_size=args.batch_size, shuffle=False,
                                           num_workers=args.workers, pin_memory=True, generator=generator,
                                           prefetch_factor=4 if args.workers else None)
        meta = {'split': args.split, 'manifests': str(args.manifests), 'augment': args.augment if train else 'none',
                'seed': args.seed if train else None, 'paths': [p for p, _ in dataset.rows]}
        run(models, data, len(dataset), device, args.output, meta)
        return

    names = list(DISTORTIONS) if args.distortions == ['all'] else args.distortions
    for base, manifest in parse_tests(args.test).items():
        for name in names:
            dataset = DistortedTest(manifest, DISTORTIONS[name], normalize=False)
            meta = {'split': 'test', 'manifests': manifest, 'base': base, 'distortion': name,
                    'paths': [p for p, _ in dataset.rows]}
            run(models, test_loader(dataset, args.batch_size, args.workers), len(dataset), device,
                args.output / f'{base}__{name}', meta)


if __name__ == '__main__':
    main()
