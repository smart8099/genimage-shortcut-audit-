"""Build the debiased GenImage condition: re-encode every AI (PNG) image in the manifests as JPEG.

Real images are not re-encoded; they are symlinked so the output tree mirrors the original and one
`dataset_root` serves both classes. New manifests keep the same image IDs and splits as the input
manifests; only the AI rows change (path -> .jpg, format, bytes, sha256), with `source_path` recording
the original file. Applies to train, dev AND test, so the test set also exists in a debiased form.

Chroma subsampling is set explicitly: Pillow's default for these qualities is 4:2:0, which would
differ from most real ImageNet JPEGs (see reports/*_jpeg/jpeg_summary.json) and add a new shortcut.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from PIL import Image, features

SUBSAMPLING = {'4:4:4': 0, '4:2:2': 1, '4:2:0': 2}


def sha_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def convert(job):
    src, dst, quality, subsampling = job
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():  # resumable: finished files were renamed atomically
        tmp = dst.with_name(f'.{dst.name}.{os.getpid()}.tmp')
        with Image.open(src) as im:
            if im.mode == 'RGBA' and im.getchannel('A').getextrema()[0] == 255:
                im = im.convert('RGB')  # fully opaque alpha carries nothing (e.g. GenImage ADM)
            if im.mode != 'RGB':
                raise ValueError(f'Unexpected mode {im.mode} for {src}')
            im.save(tmp, 'JPEG', quality=quality, subsampling=subsampling, optimize=False, progressive=False)
        os.replace(tmp, dst)
    with Image.open(dst) as check:
        check.load()
        size = check.size
    return str(dst), dst.stat().st_size, sha_file(dst), size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifests', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True, help='New image tree, e.g. data/derived/genimage_sd14_fakejpeg_q96')
    parser.add_argument('--output-manifests', type=Path, required=True)
    parser.add_argument('--quality', type=int, default=96)
    parser.add_argument('--subsampling', choices=sorted(SUBSAMPLING), default='4:4:4')
    parser.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    args = parser.parse_args()
    if args.output_manifests.exists():
        parser.error('Output manifests already exist; choose a new directory.')
    params_file = args.output_root / 'conversion_params.json'
    params = {'quality': args.quality, 'subsampling': args.subsampling, 'source_manifests': str(args.manifests.resolve())}
    if params_file.exists() and json.loads(params_file.read_text()) != params:
        parser.error(f'{args.output_root} was built with different parameters; use a new directory.')
    in_summary = json.loads((args.manifests / 'summary.json').read_text())
    src_root = Path(in_summary['dataset_root'])
    out_root = args.output_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    params_file.write_text(json.dumps(params, indent=2) + '\n')

    splits, fields = {}, None
    for split in ('train', 'dev', 'test'):
        with (args.manifests / f'{split}.csv').open(newline='') as stream:
            reader = csv.DictReader(stream)
            splits[split] = list(reader)
            fields = reader.fieldnames
    jobs, links = [], []
    for rows in splits.values():
        for row in rows:
            if row['class_name'] == 'ai':
                jobs.append((src_root / row['path'], out_root / Path(row['path']).with_suffix('.jpg'),
                             args.quality, SUBSAMPLING[args.subsampling]))
            else:
                links.append(row['path'])
    for rel in links:
        dst = out_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.is_symlink():
            dst.symlink_to(src_root / rel)
    print(f'{len(links)} real images linked; converting {len(jobs)} AI images with {args.workers} workers '
          f'(Q{args.quality}, {args.subsampling}, libjpeg {features.version("jpg")})', flush=True)

    results = {}
    with Pool(args.workers) as pool:
        for i, (dst, size, digest, dims) in enumerate(pool.imap_unordered(convert, jobs, chunksize=64), 1):
            results[dst] = (size, digest, dims)
            if i % 10000 == 0:
                print(f'{i}/{len(jobs)} converted', flush=True)

    args.output_manifests.mkdir(parents=True)
    out_fields = fields + ['source_path']
    counts = {}
    for split, rows in splits.items():
        out_rows = []
        for row in rows:
            new = dict(row, source_path=row['path'])
            if row['class_name'] == 'ai':
                rel = str(Path(row['path']).with_suffix('.jpg'))
                size, digest, dims = results[str(out_root / rel)]
                if dims != (int(row['width']), int(row['height'])):
                    raise RuntimeError(f'Dimension change for {rel}')
                new.update(path=rel, format='JPEG', bytes=size, sha256=digest)
            out_rows.append(new)
        with (args.output_manifests / f'{split}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=out_fields)
            writer.writeheader()
            writer.writerows(out_rows)
        counts[split] = dict(Counter((r['class_name'], r['format']) for r in out_rows).most_common())
        counts[split] = {f'{c}/{f}': n for (c, f), n in counts[split].items()}
    summary = {
        'dataset_root': str(out_root), 'condition': f'fake_to_jpeg_q{args.quality}_{args.subsampling}',
        'source_manifests': str(args.manifests.resolve()), 'source_dataset_root': str(src_root),
        'source_summary_sha256': sha_file(args.manifests / 'summary.json'),
        'seed': in_summary.get('seed'), 'dev_fraction': in_summary.get('dev_fraction'),
        'jpeg': {'quality': args.quality, 'subsampling': args.subsampling, 'optimize': False, 'progressive': False},
        'software': {'python': sys.version.split()[0], 'pillow': Image.__version__, 'libjpeg': features.version('jpg'),
                     'libjpeg_turbo': features.check('libjpeg_turbo')},
        'script_sha256': sha_file(Path(__file__)), 'counts': counts,
        'policy': 'Same image IDs and splits as the source manifests. AI images re-encoded once from the original PNG; real images untouched (symlinks).',
    }
    summary['output_sha256'] = {p.name: sha_file(p) for p in sorted(args.output_manifests.glob('*.csv'))}
    (args.output_manifests / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary['counts'], indent=2))
    print(f'Manifests saved to {args.output_manifests}')


if __name__ == '__main__':
    main()
