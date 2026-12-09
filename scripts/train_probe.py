"""Train linear probes (logistic regression) on frozen features and score every test feature set (RQ3).

One probe = (backbone, condition, augmentation, seed). Features come from extract_features.py:
    train: <features>/train/<condition>_<augment>_s<seed>/<backbone>.npy
    dev:   <features>/dev/<condition>/<backbone>.npy
    test:  <features>/test/<base>__<distortion>/<backbone>.npy   (all found sets are scored)
Features are standardized with training statistics. AdamW, minibatches, early stopping on dev loss.
Outputs mirror the ResNet runs so summarize_results.py works unchanged:
    runs/probe_<backbone>/<condition>_<augment>_s<seed>/{final_metrics.json, robustness/<base>__<distortion>.{json,csv}}

    python scripts/train_probe.py --backbone clip            # every probe whose features exist
"""
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import summarize  # noqa: E402


def load(folder, backbone):
    x = np.load(folder / f'{backbone}.npy').astype(np.float32)
    y = np.load(folder / 'labels.npy').astype(np.float32)
    return torch.from_numpy(x), torch.from_numpy(y)


def train_one(xtr, ytr, xdev, ydev, seed, device, epochs=100, patience=5, lr=1e-3, weight_decay=1e-4, batch=4096):
    torch.manual_seed(seed)
    probe = nn.Linear(xtr.shape[1], 1).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    xtr, ytr, xdev, ydev = xtr.to(device), ytr.to(device), xdev.to(device), ydev.to(device)
    generator = torch.Generator(device='cpu').manual_seed(seed)
    best, best_state, stale, history = float('inf'), None, 0, []
    for epoch in range(epochs):
        order = torch.randperm(len(xtr), generator=generator).to(device)
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            loss = loss_fn(probe(xtr[idx]).squeeze(1), ytr[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            dev_loss = loss_fn(probe(xdev).squeeze(1), ydev).item()
        history.append({'epoch': epoch, 'dev_loss': dev_loss})
        if dev_loss < best - 1e-6:
            best, best_state, stale = dev_loss, {k: v.clone() for k, v in probe.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= patience:
                break
    probe.load_state_dict(best_state)
    return probe, best, history


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--backbone', choices=('clip', 'dinov2'), required=True)
    parser.add_argument('--features', type=Path, default=Path('runs/features'))
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    out_root = args.output_root or Path(f'runs/probe_{args.backbone}')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tests = sorted(p for p in (args.features / 'test').iterdir() if (p / 'done.json').exists())
    test_data = {p.name: load(p, args.backbone) for p in tests}
    test_paths = {p.name: (p / 'paths.txt').read_text().split('\n')[:-1] for p in tests}
    print(f'{len(tests)} test feature sets: {[p.name for p in tests]}', flush=True)

    for train_dir in sorted(p for p in (args.features / 'train').iterdir() if (p / 'done.json').exists()):
        condition, rest = train_dir.name.split('_', 1)
        augment, seed = rest.rsplit('_s', 1)
        seed = int(seed)
        out = out_root / train_dir.name
        if (out / 'final_metrics.json').exists() and not args.overwrite:
            new_tests = [t for t in test_data if not (out / 'robustness' / f'{t}.json').exists()]
            if not new_tests:
                print(f'{out}: done', flush=True)
                continue
        xtr, ytr = load(train_dir, args.backbone)
        xdev, ydev = load(args.features / 'dev' / condition, args.backbone)
        mean, std = xtr.mean(0), xtr.std(0) + 1e-6
        norm = lambda x: (x - mean) / std  # noqa: E731
        probe, dev_loss, history = train_one(norm(xtr), ytr, norm(xdev), ydev, seed, device)
        out.mkdir(parents=True, exist_ok=True)
        (out / 'robustness').mkdir(exist_ok=True)
        results = {'backbone': args.backbone, 'condition': condition, 'augment': augment, 'seed': seed,
                   'best_dev_loss': dev_loss, 'epochs_run': len(history), 'eval': {}}
        with torch.no_grad():
            for tag, (x, y) in test_data.items():
                scores = torch.sigmoid(probe(norm(x).to(device)).squeeze(1)).cpu().numpy()
                labels = y.numpy().astype(int)
                base, dist = tag.split('__')
                metrics = {'base': base, 'distortion': dist, **summarize(labels, scores)}
                (out / 'robustness' / f'{tag}.json').write_text(json.dumps(metrics, indent=2) + '\n')
                with (out / 'robustness' / f'{tag}.csv').open('w', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['path', 'label', 'score'])
                    writer.writerows((p, l, f'{s:.6f}') for p, l, s in zip(test_paths[tag], labels, scores))
                if dist == 'clean':
                    results['eval'][base] = metrics
        (out / 'history.jsonl').write_text(''.join(json.dumps(h) + '\n' for h in history))
        (out / 'final_metrics.json').write_text(json.dumps(results, indent=2) + '\n')
        clean = results['eval'].get('orig', {})
        print(f'{out.name}: dev_loss={dev_loss:.4f} epochs={len(history)} '
              f'orig auc={clean.get("auc", float("nan")):.4f} bal_acc={clean.get("balanced_acc", float("nan")):.4f}',
              flush=True)


if __name__ == '__main__':
    main()
