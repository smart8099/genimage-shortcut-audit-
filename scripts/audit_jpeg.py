"""Estimate JPEG quality and chroma subsampling for every JPEG in a set of manifests (header only, no decode).

Quality is estimated by matching each file's quantization tables against the standard libjpeg tables
scaled for quality 1-100. Several qualities can produce identical tables (e.g. 96-97 for luma), so the
matching range is recorded. Files whose tables match no standard quality are marked 'custom'.
"""
import argparse
import csv
import json
import os
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from PIL import Image, JpegImagePlugin

# Annex K tables, natural (row-major) order, which is what Pillow's `quantization` returns.
STD_LUMA = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
            14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
            49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]
STD_CHROMA = [17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
              47, 66, 99, 99, 99, 99, 99, 99] + [99] * 32
SUBSAMPLING = {-1: 'other', 0: '4:4:4', 1: '4:2:2', 2: '4:2:0'}


def scaled(table, quality):
    scale = 5000 // quality if quality < 50 else 200 - 2 * quality
    return [min(255, max(1, (v * scale + 50) // 100)) for v in table]


TABLES = {q: (scaled(STD_LUMA, q), scaled(STD_CHROMA, q)) for q in range(1, 101)}


def estimate(qtables):
    luma, chroma = list(qtables.get(0, [])), list(qtables.get(1, qtables.get(0, [])))
    exact = [q for q, (l, c) in TABLES.items() if l == luma and (len(qtables) == 1 or c == chroma)]
    if exact:
        return min(exact), max(exact), 'standard'
    nearest = min(TABLES, key=lambda q: sum(abs(a - b) for a, b in zip(TABLES[q][0], luma)))
    return nearest, nearest, 'custom'


def inspect(args):
    root, path = args
    try:
        with Image.open(root / path) as im:
            if im.format != 'JPEG':
                return {'path': path, 'error': f'not JPEG: {im.format}'}
            q_min, q_max, kind = estimate(im.quantization)
            return {'path': path, 'quality_min': q_min, 'quality_max': q_max, 'table_kind': kind,
                    'subsampling': SUBSAMPLING.get(JpegImagePlugin.get_sampling(im), 'other'),
                    'progressive': int(bool(im.info.get('progressive') or im.info.get('progression'))),
                    'n_tables': len(im.quantization), 'mode': im.mode}
    except Exception as exc:  # recorded, not fatal
        return {'path': path, 'error': str(exc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifests', type=Path, required=True, help='Directory with train/dev/test.csv and summary.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    args = parser.parse_args()
    root = Path(json.loads((args.manifests / 'summary.json').read_text())['dataset_root'])
    items, meta = [], {}
    for split in ('train', 'dev', 'test'):
        with (args.manifests / f'{split}.csv').open(newline='') as stream:
            for row in csv.DictReader(stream):
                if row['format'] == 'JPEG':
                    items.append((root, row['path']))
                    meta[row['path']] = (split, row['class_name'])
    print(f'{len(items)} JPEG files to inspect with {args.workers} workers', flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    fields = ['path', 'split', 'class_name', 'quality_min', 'quality_max', 'table_kind', 'subsampling',
              'progressive', 'n_tables', 'mode']
    summary = {k: Counter() for k in ('quality', 'subsampling', 'table_kind', 'quality_x_subsampling', 'progressive')}
    errors = []
    with Pool(args.workers) as pool, (args.output / 'jpeg_quality.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        for i, rec in enumerate(pool.imap(inspect, items, chunksize=256), 1):
            if 'error' in rec:
                errors.append(rec)
                continue
            split, cls = meta[rec['path']]
            writer.writerow(dict(rec, split=split, class_name=cls))
            q = f"{rec['quality_min']}" if rec['quality_min'] == rec['quality_max'] else f"{rec['quality_min']}-{rec['quality_max']}"
            q = q if rec['table_kind'] == 'standard' else f'custom(~{q})'
            group = f'{split}/{cls}'
            summary['quality'][f'{group}/{q}'] += 1
            summary['subsampling'][f"{group}/{rec['subsampling']}"] += 1
            summary['table_kind'][f"{group}/{rec['table_kind']}"] += 1
            summary['progressive'][f"{group}/{rec['progressive']}"] += 1
            summary['quality_x_subsampling'][f"{q}/{rec['subsampling']}"] += 1
            if i % 20000 == 0:
                print(f'{i} inspected', flush=True)
    result = {'manifests': str(args.manifests), 'dataset_root': str(root), 'n_inspected': len(items) - len(errors),
              'errors': errors, **{k: dict(v.most_common()) for k, v in summary.items()},
              'note': 'Quality estimated from quantization tables vs. standard libjpeg scaling; equal tables give a quality range.'}
    (args.output / 'jpeg_summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: dict(Counter(v).most_common(12)) for k, v in summary.items() if k != 'progressive'}, indent=2))
    print(f'Saved to {args.output}; {len(errors)} errors')


if __name__ == '__main__':
    main()
