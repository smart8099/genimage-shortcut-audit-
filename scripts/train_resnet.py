"""Fine-tune an ImageNet-pretrained ResNet-18 as a real (0) vs. AI (1) detector on manifest data.

One run = one (training condition, augmentation, seed). The checkpoint with the lowest dev loss is
evaluated on every --eval set; predictions are saved per image so metrics/CIs can be recomputed later.

    python scripts/train_resnet.py --train-manifests data/manifests/genimage_sd14_seed42_min224_rgb \
        --augment jpeg --seed 0 --output runs/resnet18/biased_jpeg_s0 \
        --eval test_orig=data/manifests/genimage_sd14_seed42_min224_rgb:test \
        --eval test_fakejpeg=data/manifests/genimage_sd14_seed42_fakejpeg_q96_444_min224_rgb:test
"""
import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights

sys.path.insert(0, str(Path(__file__).resolve().parent))
from genimage_data import AUGMENTATIONS, ManifestDataset, make_augment  # noqa: E402
from metrics import summarize  # noqa: E402


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model():
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def loader(dataset, args, shuffle, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers,
                                       pin_memory=True, persistent_workers=args.workers > 0, drop_last=shuffle,
                                       generator=generator, prefetch_factor=4 if args.workers > 0 else None)


@torch.no_grad()
def predict(model, data, device):
    model.eval()
    scores, labels, total_loss = [], [], 0.0
    for images, targets in data:
        images = images.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        targets = targets.to(device, non_blocking=True).float()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            logits = model(images).squeeze(1).float()
        total_loss += nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction='sum').item()
        scores.append(torch.sigmoid(logits).cpu())
        labels.append(targets.cpu())
    scores, labels = torch.cat(scores).numpy(), torch.cat(labels).numpy().astype(int)
    return scores, labels, total_loss / len(labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--train-manifests', type=Path, required=True)
    parser.add_argument('--augment', choices=AUGMENTATIONS, default='none')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--eval', action='append', default=[], metavar='NAME=MANIFEST_DIR:SPLIT')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--patience', type=int, default=3, help='Stop after this many epochs without dev-loss improvement')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--train-limit', type=int, help='Class-balanced subset size for pilots')
    parser.add_argument('--dev-limit', type=int)
    parser.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 8)))
    args = parser.parse_args()
    evals = []
    for spec in args.eval:
        name, _, rest = spec.partition('=')
        manifest, _, split = rest.rpartition(':')
        if not name or not manifest or split not in ('train', 'dev', 'test'):
            parser.error(f'Bad --eval {spec!r}; expected NAME=MANIFEST_DIR:SPLIT')
        evals.append((name, Path(manifest), split))

    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'final_metrics.json').exists():
        print(f'{args.output} already finished; skipping.')
        return
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config['train_summary'] = json.loads((args.train_manifests / 'summary.json').read_text())
    config['software'] = {'torch': torch.__version__, 'python': sys.version.split()[0]}
    (args.output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True
    train_set = ManifestDataset(args.train_manifests, 'train', train=True, augment=make_augment(args.augment),
                                limit=args.train_limit, seed=args.seed)
    # Dev uses the training condition, center crop, no augmentation.
    dev_set = ManifestDataset(args.train_manifests, 'dev', train=False, limit=args.dev_limit, seed=args.seed)
    train_loader = loader(train_set, args, shuffle=True, seed=args.seed)
    dev_loader = loader(dev_set, args, shuffle=False)
    print(f'device={device} train={len(train_set)} dev={len(dev_set)} augment={args.augment} seed={args.seed}', flush=True)

    model = build_model().to(device).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(train_loader))
    criterion = nn.BCEWithLogitsLoss()
    start_epoch, best_loss, stale = 0, float('inf'), 0
    last = args.output / 'last.pt'
    if last.exists():  # resume after preemption or timeout
        state = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        start_epoch, best_loss, stale = state['epoch'] + 1, state['best_loss'], state['stale']
        torch.set_rng_state(state['torch_rng'])
        print(f'Resumed from epoch {state["epoch"]}', flush=True)

    for epoch in range(start_epoch, args.epochs):
        if stale >= args.patience:
            break
        model.train()
        train_loader.generator.manual_seed(args.seed * 1000 + epoch)
        started, running, seen = time.time(), 0.0, 0
        for step, (images, targets) in enumerate(train_loader, 1):
            images = images.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            targets = targets.to(device, non_blocking=True).float()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                loss = criterion(model(images).squeeze(1).float(), targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running += loss.item() * len(targets)
            seen += len(targets)
            if step % 200 == 0:
                print(f'epoch {epoch} step {step}/{len(train_loader)} loss {running / seen:.4f} '
                      f'{seen / (time.time() - started):.0f} img/s', flush=True)
        scores, labels, dev_loss = predict(model, dev_loader, device)
        record = {'epoch': epoch, 'train_loss': running / seen, 'dev_loss': dev_loss, 'seconds': round(time.time() - started),
                  'lr': scheduler.get_last_lr()[0], **{f'dev_{k}': v for k, v in summarize(labels, scores).items()}}
        print(json.dumps(record), flush=True)
        with (args.output / 'history.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')
        if dev_loss < best_loss:
            best_loss, stale = dev_loss, 0
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'dev_loss': dev_loss}, args.output / 'best.pt')
        else:
            stale += 1
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                    'epoch': epoch, 'best_loss': best_loss, 'stale': stale, 'torch_rng': torch.get_rng_state()},
                   last.with_suffix('.tmp'))
        os.replace(last.with_suffix('.tmp'), last)

    best = torch.load(args.output / 'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(best['model'])
    results = {'best_epoch': best['epoch'], 'best_dev_loss': best['dev_loss'], 'eval': {}}
    for name, manifest, split in evals:
        dataset = ManifestDataset(manifest, split, train=False)
        scores, labels, loss = predict(model, loader(dataset, args, shuffle=False), device)
        results['eval'][name] = {'manifests': str(manifest), 'split': split, 'loss': loss, **summarize(labels, scores)}
        with (args.output / f'predictions_{name}.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['path', 'label', 'score'])
            writer.writerows((path, y, f'{s:.6f}') for (path, _), y, s in zip(dataset.rows, labels, scores))
        print(name, json.dumps(results['eval'][name]), flush=True)
    (args.output / 'final_metrics.json').write_text(json.dumps(results, indent=2) + '\n')
    last.unlink(missing_ok=True)  # keep only best.pt to save space


if __name__ == '__main__':
    main()
