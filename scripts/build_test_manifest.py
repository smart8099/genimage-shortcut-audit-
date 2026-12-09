"""Build a test-only manifest from one extracted GenImage subset's `val` folder (unseen generators).

Same columns as build_manifests.py output, so eval and conversion scripts work unchanged. train.csv and
dev.csv are written header-only. Filtering mirrors the training policy for REAL images (min side >= 224,
RGB): they are ImageNet photos like the training reals. AI images keep any size >= --min-fake-side,
because some generators produce images smaller than the 224 training crop (e.g. BigGAN 128x128);
evaluation then center-crops min(224, side) with no resize (see eval_distortions.py).

Rows are dropped for: decode errors, non-RGB mode, size limits, duplicates within the set (first path
kept), and any file whose SHA256 also appears in the training audit (--exclude-hashes).

    python scripts/build_test_manifest.py --root data/raw/genimage_adm --output data/manifests/genimage_adm_test \
        --exclude-hashes reports/genimage_sd14/images.csv
"""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from PIL import Image

FIELDS = ['path', 'source_split', 'class_name', 'label', 'format', 'width', 'height', 'mode', 'bytes', 'sha256']


def inspect(job):
    root, relative = job
    path = root / relative
    try:
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        with Image.open(path) as im:
            fmt, width, height, mode = im.format, im.width, im.height, im.mode
            im.load()
            # RGBA is usable only if the alpha channel is fully opaque (then it carries no information)
            opaque = im.getchannel('A').getextrema()[0] == 255 if mode == 'RGBA' else None
        return {'path': relative, 'format': fmt, 'width': width, 'height': height, 'mode': mode,
                'bytes': path.stat().st_size, 'sha256': digest.hexdigest(), 'opaque': opaque}, None
    except Exception as exc:
        return None, {'path': relative, 'reason': 'decode_error', 'detail': str(exc)}


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, required=True, help='Extraction directory; nesting is allowed')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--exclude-hashes', type=Path, nargs='*', default=[], help='CSV(s) with a sha256 column')
    parser.add_argument('--min-real-side', type=int, default=224)
    parser.add_argument('--min-fake-side', type=int, default=64)
    parser.add_argument('--modes', nargs='+', default=['RGB'])
    parser.add_argument('--fake-modes', nargs='+', default=['RGB', 'RGBA'],
                        help='Modes allowed for AI images; RGBA only when alpha is fully opaque (e.g. ADM)')
    parser.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 8)))
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a new directory.')
    roots = [p.parent for p in args.root.rglob('val') if p.is_dir()
             and all((p / c).is_dir() for c in ('ai', 'nature'))]
    if len(roots) != 1:
        raise SystemExit(f'Expected one dataset with val/ai and val/nature folders; found {roots}')
    root = roots[0].resolve()

    excluded_hashes = set()
    for path in args.exclude_hashes:
        with path.open(newline='') as stream:
            excluded_hashes.update(r['sha256'] for r in csv.DictReader(stream))

    jobs = []
    for cls in ('nature', 'ai'):
        jobs += [(root, str(p.relative_to(root))) for p in sorted((root / 'val' / cls).rglob('*'))
                 if p.is_file() and not p.name.startswith('.')]
    print(f'{root}: inspecting {len(jobs)} files with {args.workers} workers', flush=True)
    with Pool(args.workers) as pool:
        results = pool.map(inspect, jobs, chunksize=64)

    kept, removed, seen = [], [], {}
    for row, error in results:
        if error:
            removed.append(error)
            continue
        cls = row['path'].split('/')[1]
        row.update(source_split='val', class_name=cls, label='1' if cls == 'ai' else '0')
        min_side = args.min_fake_side if cls == 'ai' else args.min_real_side
        reasons = []
        if min(row['width'], row['height']) < min_side:
            reasons.append(f'min_side<{min_side}')
        if row['mode'] not in (args.fake_modes if cls == 'ai' else args.modes):
            reasons.append(f"mode={row['mode']}")
        elif row['mode'] == 'RGBA' and not row['opaque']:
            reasons.append('rgba_not_opaque')
        if row['sha256'] in excluded_hashes:
            reasons.append('in_training_audit')
        if row['sha256'] in seen:
            reasons.append('duplicate_in_test')
        if reasons:
            removed.append({'path': row['path'], 'reason': '+'.join(reasons), 'detail': seen.get(row['sha256'], '')})
            continue
        seen[row['sha256']] = row['path']
        row.pop('opaque')
        kept.append(row)

    args.output.mkdir(parents=True)
    out_fields = FIELDS + ['split']
    for split in ('train', 'dev'):
        with (args.output / f'{split}.csv').open('w', newline='') as stream:
            csv.DictWriter(stream, fieldnames=out_fields).writeheader()
    with (args.output / 'test.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=out_fields)
        writer.writeheader()
        writer.writerows(dict(r, split='test') for r in sorted(kept, key=lambda r: r['path']))
    with (args.output / 'excluded.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['path', 'reason', 'detail'])
        writer.writeheader()
        writer.writerows(removed)
    summary = {
        'dataset_root': str(root), 'test_only': True,
        'counts': {'test': dict(Counter(r['class_name'] for r in kept))},
        'formats': dict(Counter(f"{r['class_name']}/{r['format']}" for r in kept)),
        'dimensions_top': dict(Counter(f"{r['class_name']}/{r['width']}x{r['height']}" for r in kept).most_common(10)),
        'excluded': dict(Counter(f"{r['path'].split('/')[1]}/{r['reason']}" for r in removed)),
        'modes_kept': dict(Counter(f"{r['class_name']}/{r['mode']}" for r in kept)),
        'filter': {'min_real_side': args.min_real_side, 'min_fake_side': args.min_fake_side, 'modes': args.modes,
                   'fake_modes': args.fake_modes, 'rgba_rule': 'kept only if alpha is 255 everywhere; read as RGB'},
        'exclude_hashes_from': [str(p) for p in args.exclude_hashes],
        'script_sha256': sha_file(__file__),
    }
    summary['output_sha256'] = {p.name: sha_file(p) for p in sorted(args.output.glob('*.csv'))}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: summary[k] for k in ('counts', 'formats', 'dimensions_top', 'excluded')}, indent=2))


if __name__ == '__main__':
    main()
