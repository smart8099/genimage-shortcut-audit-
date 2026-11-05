"""Manifest-based GenImage dataset with a fixed-size crop and NO resize (size-bias policy), plus augmentations.

Use with manifests from filter_manifests.py, where every image has min side >= crop size.
Resizing is deliberately absent: GenImage fakes are all 512x512 while real images vary, so a resize
would apply interpolation only to (most) real images and create a new shortcut.

Augmentations run AFTER the crop, identically for both classes, and never change the image size
(the "resize" augmentation downsamples and upsamples back), so the size policy still holds.

    train = ManifestDataset('data/manifests/<condition>', 'train', train=True, augment=make_augment('all'))
    image, label = train[0]
"""
import csv
import io
import json
import random
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
import torch
from torchvision.transforms import v2 as T

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MEAN, CLIP_STD = (0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758)
AUGMENTATIONS = ('none', 'jpeg', 'blur_resize_noise', 'all')


def jpeg(image, rng):
    """Re-encode at a random quality in [30, 100] (Wang et al. 2020); random subsampling."""
    buffer = io.BytesIO()
    image.save(buffer, 'JPEG', quality=rng.randint(30, 100), subsampling=rng.choice([0, 2]))
    with Image.open(buffer) as out:
        return out.convert('RGB')


def blur(image, rng):
    """Gaussian blur, sigma in [0, 3] (Wang et al. 2020)."""
    return image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.0, 3.0)))


def resize(image, rng):
    """Downsample by 0.5-1.0 and upsample back: resampling traces without changing the size."""
    w, h = image.size
    scale = rng.uniform(0.5, 1.0)
    methods = [Image.Resampling.NEAREST, Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.LANCZOS]
    small = image.resize((max(1, round(w * scale)), max(1, round(h * scale))), rng.choice(methods))
    return small.resize((w, h), rng.choice(methods))


def noise(image, rng):
    """Additive Gaussian noise, sigma in [0, 10] on the 0-255 scale."""
    array = np.asarray(image, dtype=np.float32)
    array = array + np.random.default_rng(rng.getrandbits(32)).normal(0.0, rng.uniform(0.0, 10.0), array.shape)
    return Image.fromarray(np.clip(array + 0.5, 0, 255).astype(np.uint8))


class Augment:
    """Each selected operation is applied independently with probability p, in random order."""

    def __init__(self, ops, p=0.5):
        self.ops, self.p = list(ops), p

    def __call__(self, image):
        rng = random.Random(torch.randint(0, 2**62, ()).item())  # follows the DataLoader worker's torch seed
        ops = self.ops[:]
        rng.shuffle(ops)
        for op in ops:
            if rng.random() < self.p:
                image = op(image, rng)
        return image


def make_augment(name, p=0.5):
    ops = {'none': [], 'jpeg': [jpeg], 'blur_resize_noise': [blur, resize, noise], 'all': [jpeg, blur, resize, noise]}[name]
    return Augment(ops, p) if ops else None


class ManifestDataset(torch.utils.data.Dataset):
    def __init__(self, manifest_dir, split, train, crop=224, augment=None, mean=IMAGENET_MEAN, std=IMAGENET_STD,
                 limit=None, seed=0):
        manifest_dir = Path(manifest_dir)
        self.root = Path(json.loads((manifest_dir / 'summary.json').read_text())['dataset_root'])
        with (manifest_dir / f'{split}.csv').open(newline='') as stream:
            self.rows = [(r['path'], int(r['label'])) for r in csv.DictReader(stream)]
        if limit and limit < len(self.rows):  # class-stratified, seed-fixed subset for pilots
            rng = random.Random(seed)
            by_label = {y: [r for r in self.rows if r[1] == y] for y in (0, 1)}
            self.rows = sorted(r for y in (0, 1) for r in rng.sample(by_label[y], min(len(by_label[y]), limit // 2)))
        self.augment = augment
        self.crop_size = crop
        self.crop = T.RandomCrop(crop) if train else T.CenterCrop(crop)
        self.to_tensor = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(mean, std)])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, label = self.rows[index]
        with Image.open(self.root / path) as im:
            image = im.convert('RGB')
        if min(image.size) < self.crop_size:
            raise ValueError(f'{path} is smaller than the crop; use filtered manifests')
        image = self.crop(image)
        if self.augment is not None:
            image = self.augment(image)
        return self.to_tensor(image), label
