"""Build reproducible GenImage splits from the audit, without editing images."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath


def sha_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(rows, audit, seed, fraction):
    required = {'path', 'source_split', 'class_name', 'label', 'sha256'}
    paths = set()
    labels_by_hash = defaultdict(set)
    actual_counts = Counter()
    for row in rows:
        if not required <= row.keys():
            raise ValueError('Input CSV is missing required columns')
        path = PurePosixPath(row['path'])
        if path.is_absolute() or '..' in path.parts or row['path'] in paths:
            raise ValueError(f'Unsafe or repeated path: {path}')
        paths.add(row['path'])
        if row['source_split'] not in ('train', 'val') or (row['class_name'], row['label']) not in (('nature', '0'), ('ai', '1')):
            raise ValueError(f'Invalid split/class/label: {path}')
        if not re.fullmatch('[0-9a-f]{64}', row['sha256']):
            raise ValueError(f'Invalid SHA256: {path}')
        labels_by_hash[row['sha256']].add(row['label'])
        actual_counts[f"{row['source_split']}/{row['class_name']}"] += 1
    if dict(actual_counts) != audit['counts']:
        raise ValueError('CSV counts differ from audit.json; use matching audit outputs')
    if audit.get('label_conflicts') or any(len(v) > 1 for v in labels_by_hash.values()):
        raise ValueError('Conflicting labels require review before splitting')
    errors = audit['decode_errors']
    if any(e['path'] in paths for e in errors):
        raise ValueError('Unreadable image also appears in CSV; rerun the audit')
    excluded = [{'path': e['path'], 'reason': 'decode_error', 'detail': e['error']} for e in errors]
    test = sorted((r for r in rows if r['source_split'] == 'val'), key=lambda r: r['path'])
    if {r['label'] for r in test} != {'0', '1'}:
        raise ValueError('Test set must contain both labels')
    test_hashes = {r['sha256'] for r in test}
    kept = {}
    for row in sorted((r for r in rows if r['source_split'] == 'train'), key=lambda r: r['path']):
        digest = row['sha256']
        if digest in test_hashes:
            excluded.append({'path': row['path'], 'reason': 'overlap_with_test', 'detail': digest})
        elif digest in kept:
            excluded.append({'path': row['path'], 'reason': 'duplicate_training_image', 'detail': kept[digest]['path']})
        else:
            kept[digest] = row
    train, dev = [], []
    for label in ('0', '1'):
        # Hash-based ordering avoids dependence on filesystem or CSV row order.
        group = sorted((r for r in kept.values() if r['label'] == label),
                       key=lambda r: (hashlib.sha256(f"{seed}:{r['sha256']}".encode()).hexdigest(), r['path']))
        if len(group) < 2:
            raise ValueError(f'Not enough unique training images for label {label}')
        n_dev = min(len(group) - 1, max(1, int(len(group) * fraction + 0.5)))
        dev.extend(group[:n_dev])
        train.extend(group[n_dev:])
    splits = {'train': train, 'dev': dev, 'test': test}
    hash_sets = {s: {r['sha256'] for r in records} for s, records in splits.items()}
    if any(hash_sets[a] & hash_sets[b] for a, b in [('train', 'dev'), ('train', 'test'), ('dev', 'test')]):
        raise ValueError('Internal error: hash overlap between final splits')
    if sum(map(len, splits.values())) + len(excluded) != len(rows) + len(errors):
        raise ValueError('Internal error: image accounting mismatch')
    return splits, excluded


def write_csv(path, rows, fields):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-dir', type=Path, default=Path('reports/genimage_sd14'))
    parser.add_argument('--output', type=Path, default=Path('data/manifests/genimage_sd14_seed42'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--dev-fraction', type=float, default=0.1)
    args = parser.parse_args()
    if not 0 < args.dev_fraction < 1:
        parser.error('--dev-fraction must be between 0 and 1')
    if args.output.exists():
        parser.error('Output already exists. Use a new directory to preserve existing splits.')
    csv_path, audit_path = args.audit_dir / 'images.csv', args.audit_dir / 'audit.json'
    audit = json.loads(audit_path.read_text())
    with csv_path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        fields = reader.fieldnames
    if not rows or not fields or 'split' in fields:
        raise ValueError('Expected a nonempty original audit CSV without a split column')
    splits, excluded = build(rows, audit, args.seed, args.dev_fraction)
    args.output.mkdir(parents=True)
    for split, records in splits.items():
        write_csv(args.output / f'{split}.csv', [dict(r, split=split) for r in sorted(records, key=lambda r: r['path'])], fields + ['split'])
    write_csv(args.output / 'excluded.csv', excluded, ['path', 'reason', 'detail'])
    test_unique = len({r['sha256'] for r in splits['test']})
    summary = {
        'dataset_root': audit['root'], 'seed': args.seed, 'dev_fraction': args.dev_fraction,
        'split_method': 'SHA256(seed:content_sha256) order within binary label; nearest integer dev count',
        'inputs': {str(p): sha_file(p) for p in (csv_path, audit_path)},
        'script_sha256': sha_file(Path(__file__)),
        'counts': {s: dict(Counter(r['class_name'] for r in records)) for s, records in splits.items()},
        'exclusions': dict(Counter(r['reason'] for r in excluded)),
        'test_duplicate_extra_rows': len(splits['test']) - test_unique,
        'cross_split_hash_overlap': 0,
        'policy': 'Source val retained as test, including within-test duplicates. Exclude train hashes found in test; keep lexicographically first remaining train path per hash. Original files unchanged.',
        'limitations': 'Exact file hashes only; near-duplicates and recompressed copies are not detected. Split stratification is by real/AI label, not ImageNet semantic class.',
    }
    summary['output_sha256'] = {p.name: sha_file(p) for p in sorted(args.output.glob('*.csv'))}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    print(f'\nManifests saved to {args.output}')


if __name__ == '__main__':
    main()
