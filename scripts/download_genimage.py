"""Download only SD v1.4 from a pinned third-party mirror; verify SHA256."""
import argparse
import hashlib
import json
from pathlib import Path

REPO = 'ENSTA-U2IS/GenImage'
REVISION = 'e0e56803752d519fde43af038314db5e84bcfa8f'
PREFIX = 'stable_diffusion_v_1_4/'


def verify(path, record):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    if path.stat().st_size != record['bytes'] or digest.hexdigest() != record['sha256']:
        raise RuntimeError(f'Integrity check failed: {path}. Move the bad file aside before retrying.')
    print(f'Verified {path.name}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--plan', action='store_true', help='Print sizes without downloading images')
    parser.add_argument('--verify-only', action='store_true', help='Verify completed downloads offline')
    args = parser.parse_args()
    if args.verify_only:
        manifest = json.loads((args.destination / 'download_manifest.json').read_text())
        if manifest['repo'] != REPO or manifest['revision'] != REVISION:
            raise RuntimeError('Unexpected download manifest')
        for record in manifest['files']:
            verify(args.destination / record['path'], record)
        return
    from huggingface_hub import HfApi, hf_hub_download
    info = HfApi().dataset_info(REPO, revision=REVISION, files_metadata=True)
    files = sorted((f for f in info.siblings if f.rfilename.startswith(PREFIX)), key=lambda f: f.rfilename)
    expected = {PREFIX + f'imagenet_ai_0419_sdv4.z{i:02d}' for i in range(1, 30)}
    expected.add(PREFIX + 'imagenet_ai_0419_sdv4.zip')
    if {f.rfilename for f in files} != expected:
        raise RuntimeError('Unexpected archive parts; inspect source before downloading')
    records = []
    for f in files:
        if f.size is None or not f.lfs or not f.lfs.sha256:
            raise RuntimeError(f'Missing size or checksum: {f.rfilename}')
        records.append({'path': f.rfilename, 'bytes': f.size, 'sha256': f.lfs.sha256})
    manifest = {'repo': REPO, 'revision': REVISION, 'source_type': 'third-party mirror', 'files': records}
    print(f'{len(files)} files, {sum(f.size for f in files) / 1e9:.2f} GB compressed', flush=True)
    if args.plan:
        print(json.dumps(manifest, indent=2))
        return
    args.destination.mkdir(parents=True, exist_ok=True)
    for record in records:
        path = Path(hf_hub_download(repo_id=REPO, repo_type='dataset', revision=REVISION,
                                   filename=record['path'], local_dir=args.destination))
        verify(path, record)
    (args.destination / 'download_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
