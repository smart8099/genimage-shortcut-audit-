"""Remove rows that carry size or colour-mode shortcuts, consistently across splits and conditions.

GenImage SD1.4 fakes are all 512x512 RGB; real ImageNet images vary in size and include grayscale (L)
and CMYK files. To train with a fixed-size crop and NO resize (resizing leaves interpolation traces on
real images only), every image must have min(width, height) >= the crop size. Grayscale/CMYK reals
would be the only images without chroma information, so they are removed too.

Filtering uses the original audit columns (width, height, mode), so running it on the original and
the fake->JPEG manifests removes exactly the same image IDs.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def sha_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifests', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--min-side', type=int, default=224)
    parser.add_argument('--modes', nargs='+', default=['RGB'])
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a new directory.')
    in_summary = json.loads((args.manifests / 'summary.json').read_text())
    args.output.mkdir(parents=True)
    counts, removed, removed_rows = {}, Counter(), []
    for split in ('train', 'dev', 'test'):
        with (args.manifests / f'{split}.csv').open(newline='') as stream:
            reader = csv.DictReader(stream)
            rows, fields = list(reader), reader.fieldnames
        kept = []
        for row in rows:
            reasons = []
            if min(int(row['width']), int(row['height'])) < args.min_side:
                reasons.append(f'min_side<{args.min_side}')
            if row['mode'] not in args.modes:
                reasons.append(f"mode={row['mode']}")
            if reasons:
                reason = '+'.join(reasons)
                removed[f"{split}/{row['class_name']}/{reason}"] += 1
                removed_rows.append({'path': row['path'], 'split': split, 'class_name': row['class_name'], 'reason': reason})
            else:
                kept.append(row)
        with (args.output / f'{split}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(kept)
        counts[split] = dict(Counter(r['class_name'] for r in kept))
    with (args.output / 'filtered_out.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['path', 'split', 'class_name', 'reason'])
        writer.writeheader()
        writer.writerows(removed_rows)
    summary = dict(in_summary)
    summary.pop('output_sha256', None)
    summary.update({
        'source_manifests': str(args.manifests.resolve()),
        'source_summary_sha256': sha_file(args.manifests / 'summary.json'),
        'filter': {'min_side': args.min_side, 'modes': args.modes},
        'filter_script_sha256': sha_file(Path(__file__)),
        'counts': counts, 'filtered_out': dict(sorted(removed.items())),
        'filter_note': 'Use with fixed-size crops and no resize. Removes real images only on GenImage SD1.4; classes become slightly imbalanced, so report balanced accuracy.',
    })
    summary['output_sha256'] = {p.name: sha_file(p) for p in sorted(args.output.glob('*.csv'))}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({'counts': counts, 'filtered_out': summary['filtered_out']}, indent=2))
    print(f'Saved to {args.output}')


if __name__ == '__main__':
    main()
