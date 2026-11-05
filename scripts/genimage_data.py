"""Manifest-based GenImage dataset with a fixed-size crop and NO resize (size-bias policy).

Use with manifests from filter_manifests.py, where every image has min side >= crop size.
Resizing is deliberately absent: GenImage fakes are all 512x512 while real images vary, so a resize
would apply interpolation only to (most) real images and create a new shortcut. Augmentations
(JPEG/blur/resize/noise) belong in `augment`, applied identically to both classes before the crop.

    train = ManifestDataset('data/manifests/<condition>', 'train', train=True)
    images, labels = train[0]
"""
import csv
import json
from pathlib import Path
from PIL import Image
import torch
from torchvision.transforms import v2 as T

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MEAN, CLIP_STD = (0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758)


class ManifestDataset(torch.utils.data.Dataset):
    def __init__(self, manifest_dir, split, train, crop=224, augment=None, mean=IMAGENET_MEAN, std=IMAGENET_STD):
        manifest_dir = Path(manifest_dir)
        self.root = Path(json.loads((manifest_dir / 'summary.json').read_text())['dataset_root'])
        with (manifest_dir / f'{split}.csv').open(newline='') as stream:
            self.rows = [(r['path'], int(r['label'])) for r in csv.DictReader(stream)]
        self.augment = augment
        self.crop = T.RandomCrop(crop) if train else T.CenterCrop(crop)
        self.to_tensor = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(mean, std)])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, label = self.rows[index]
        with Image.open(self.root / path) as im:
            image = im.convert('RGB')
        if min(image.size) < self.crop.size[0]:
            raise ValueError(f'{path} is smaller than the crop; use filtered manifests')
        if self.augment is not None:
            image = self.augment(image)
        return self.to_tensor(self.crop(image)), label
