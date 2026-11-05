"""Audit original images without modifying them. Labels: real=0, AI=1."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Extraction directory; nesting is allowed')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    roots = [p.parent for p in args.root.rglob('train') if p.is_dir()
             and all((p.parent / s / c).is_dir() for s in ('train', 'val') for c in ('ai', 'nature'))]
    if len(roots) != 1:
        raise SystemExit(f'Expected one dataset with train/val and ai/nature folders; found {roots}')
    root = roots[0]
    args.output.mkdir(parents=True, exist_ok=True)
    counts, formats, dimensions = Counter(), Counter(), Counter()
    hashes = defaultdict(list)
    errors = []
    fields = ['path', 'source_split', 'class_name', 'label', 'format', 'width', 'height', 'mode', 'bytes', 'sha256']
    with (args.output / 'images.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        for split in ('train', 'val'):
            for cls, label in (('nature', 0), ('ai', 1)):
                files = sorted(p for p in (root / split / cls).rglob('*') if p.is_file() and not p.name.startswith('.'))
                for path in files:
                    relative = str(path.relative_to(root))
                    try:
                        digest = hashlib.sha256()
                        with path.open('rb') as stream:
                            for block in iter(lambda: stream.read(1024 * 1024), b''):
                                digest.update(block)
                        with Image.open(path) as im:
                            fmt, width, height, mode = im.format, im.width, im.height, im.mode
                            im.load()
                        sha = digest.hexdigest()
                        writer.writerow(dict(zip(fields, [relative, split, cls, label, fmt, width, height, mode, path.stat().st_size, sha])))
                        counts[f'{split}/{cls}'] += 1
                        formats[f'{split}/{cls}/{fmt}'] += 1
                        dimensions[f'{split}/{cls}/{width}x{height}'] += 1
                        hashes[sha].append({'path': relative, 'split': split, 'label': label})
                    except Exception as exc:
                        errors.append({'path': relative, 'error': str(exc)})
                print(f'{split}/{cls}: {counts[f"{split}/{cls}"]} decoded images', flush=True)
    duplicates = [v for v in hashes.values() if len(v) > 1]
    overlap = [v for v in duplicates if len({x['split'] for x in v}) > 1]
    conflicts = [v for v in duplicates if len({x['label'] for x in v}) > 1]
    summary = {'root': str(root.resolve()), 'counts': dict(counts), 'formats': dict(formats),
               'dimensions': dict(dimensions), 'decode_errors': errors,
               'duplicate_groups': duplicates, 'cross_split_duplicates': overlap, 'label_conflicts': conflicts,
               'note': 'SHA256 detects identical files only, not recompressed or near-duplicate images. Source val is reserved for final testing.'}
    (args.output / 'audit.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'Audit saved in {args.output}', flush=True)
    # Unreadable files and train/val overlap are expected (GenImage ships empty PNGs; ImageNet has train/val
    # duplicates) and are handled by build_manifests.py, so they only warn. Conflicts or empty classes are fatal.
    print(f'Warnings: {len(errors)} unreadable files, {len(duplicates)} duplicate groups, '
          f'{len(overlap)} cross-split duplicate groups (handled by build_manifests.py)', flush=True)
    if conflicts or any(counts[f'{s}/{c}'] == 0 for s in ('train', 'val') for c in ('ai', 'nature')):
        raise SystemExit('Audit failed: empty class or conflicting labels. See audit.json.')


if __name__ == '__main__':
    main()
