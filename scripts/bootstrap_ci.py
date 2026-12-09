"""Bootstrap confidence intervals and paired contrasts for every model family (ResNet-18, CLIP, DINOv2 probes).

Reads the per-image score CSVs written by eval_distortions.py / train_probe.py:
    <runs-root>/<condition>_<augment>_s<seed>/robustness/<base>__<distortion>.csv   (path,label,score)
Metric: balanced accuracy at threshold 0.5 (same as summarize_results.py).

Uncertainty model: stratified image bootstrap (real and AI resampled separately, B replicates). One set of
resampled indices is shared by every run, model family and test tag that uses the same images, so all
contrasts are paired. Different image sets (generators) are resampled independently. Point estimates are
seed means; seed std and how many seeds agree in sign are reported next to each CI, because 3 seeds are too
few to bootstrap over.

Image sets: SD v1.4 test (bases orig + fakejpeg, all distortions) and each unseen generator X (bases X and
X_fakejpeg). Inside a set, images are aligned by (label, file stem), so the PNG and JPEG versions of a fake
line up.

Writes <out>/:
    balanced_acc_ci.csv        family, tag, condition, augment, estimate, ci_lo, ci_hi, seed_sd
    shortcut_fraction_ci.csv   gains with CIs and fraction = 1 - gain_debiased / gain_biased with CI
    unseen_mean_ci.csv         mean balanced accuracy over the unseen generators, PNG and JPEG fakes
    contrasts.csv              named paired contrasts: estimate, CI, bootstrap p, seeds agreeing in sign

    python scripts/bootstrap_ci.py --families resnet18=runs/resnet18 clip=runs/probe_clip dinov2=runs/probe_dinov2
"""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path
import numpy as np

RUN = re.compile(r'^(biased|debiased)_(none|jpeg|blur_resize_noise|all)_s(\d+)$')
CONDITIONS = ('biased', 'debiased')
AUGMENTS = ('none', 'jpeg', 'blur_resize_noise', 'all')
UNSEEN = ('biggan', 'adm', 'glide', 'vqdm', 'wukong', 'sd15', 'midjourney')


def image_set(base):
    """Which images a base uses: sd14 for orig/fakejpeg, otherwise the generator name."""
    if base in ('orig', 'fakejpeg'):
        return 'sd14'
    return base[:-len('_fakejpeg')] if base.endswith('_fakejpeg') else base


def read_scores(path):
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    keys = [(int(r['label']), Path(r['path']).stem) for r in rows]
    return keys, np.array([int(r['label']) for r in rows]), np.array([float(r['score']) for r in rows])


def load_family(root):
    """-> runs [(cond, aug, seed)], {tag: (keys, labels, correct[runs, n])}"""
    runs = sorted((m.group(1), m.group(2), int(m.group(3)), p) for p in root.iterdir()
                  if (m := RUN.match(p.name)) and (p / 'robustness').is_dir())
    tags = sorted(set.intersection(*[{f.stem for f in r[3].glob('robustness/*.csv')} for r in runs]))
    data = {}
    for tag in tags:
        ref_keys, labels, correct = None, None, []
        for *_, path in runs:
            keys, lab, score = read_scores(path / 'robustness' / f'{tag}.csv')
            order = np.argsort(np.array([f'{k[0]}/{k[1]}' for k in keys]))
            keys = [keys[i] for i in order]
            if ref_keys is None:
                ref_keys, labels = keys, lab[order]
            elif keys != ref_keys:
                raise SystemExit(f'{path}/{tag}: image list differs between runs')
            pred = score[order] >= 0.5
            correct.append(pred == (labels == 1))
        data[tag] = (ref_keys, labels, np.array(correct, dtype=np.float32))
    return [r[:3] for r in runs], data


def ci(samples, point):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    p = min(1.0, 2 * min((samples <= 0).mean(), (samples >= 0).mean()))
    return point, lo, hi, max(p, 1 / len(samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--families', nargs='+', required=True, metavar='NAME=RUNS_ROOT')
    parser.add_argument('--out', type=Path, default=Path('reports/stats'))
    parser.add_argument('--bootstrap', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--min-gain', type=float, default=0.005)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    B = args.bootstrap

    families = {}
    for spec in args.families:
        name, root = spec.split('=', 1)
        families[name] = load_family(Path(root))
        print(f'{name}: {len(families[name][0])} runs, {len(families[name][1])} test tags', flush=True)

    # One reference image order + one set of bootstrap weights per image set, shared by all families/tags.
    ref = {}
    for runs, data in families.values():
        for tag, (keys, labels, _) in data.items():
            s = image_set(tag.split('__')[0])
            if s in ref and ref[s][0] != keys:
                raise SystemExit(f'{tag}: images do not match the {s} reference set')
            ref.setdefault(s, (keys, labels))
    weights = {}
    for s, (_, labels) in sorted(ref.items()):
        w = []
        for cls in (0, 1):
            n = int((labels == cls).sum())
            w.append((rng.multinomial(n, np.full(n, 1 / n), size=B) / n).astype(np.float32))
        weights[s] = w
        print(f'image set {s}: {int((labels == 0).sum())} real, {int((labels == 1).sum())} AI', flush=True)

    # point[f][tag][(cond, aug)] -> per-seed balanced acc (seeds,); boot[f][tag][(cond, aug)] -> (B,) seed mean
    point, boot = defaultdict(dict), defaultdict(dict)
    for f, (runs, data) in families.items():
        for tag, (_, labels, correct) in data.items():
            wr, wf = weights[image_set(tag.split('__')[0])]
            per_run_point = 0.5 * (correct[:, labels == 0].mean(1) + correct[:, labels == 1].mean(1))
            per_run_boot = 0.5 * (wr @ correct[:, labels == 0].T + wf @ correct[:, labels == 1].T)  # (B, runs)
            pt, bt = {}, {}
            for model in {(c, a) for c, a, _ in runs}:
                cols = [i for i, r in enumerate(runs) if r[:2] == model]
                pt[model] = per_run_point[cols]
                bt[model] = per_run_boot[:, cols].mean(1)
            point[f][tag], boot[f][tag] = pt, bt

    def write(name, header, rows):
        with (args.out / name).open('w', newline='') as stream:
            w = csv.writer(stream)
            w.writerow(header)
            w.writerows([[f'{v:.5f}' if isinstance(v, float) else v for v in r] for r in rows])

    # 1. CI for every family x tag x model
    rows = []
    for f in families:
        for tag in sorted(point[f]):
            for model in sorted(point[f][tag]):
                p, b = point[f][tag][model], boot[f][tag][model]
                est, lo, hi, _ = ci(b, float(p.mean()))
                rows.append([f, tag, *model, len(p), est, lo, hi, float(p.std(ddof=1)) if len(p) > 1 else 0.0])
    write('balanced_acc_ci.csv', ['family', 'tag', 'condition', 'augment', 'n_seeds', 'estimate', 'ci_lo', 'ci_hi',
                                  'seed_sd'], rows)

    # 2. Shortcut fraction with CI
    rows = []
    for f in families:
        for tag in sorted(point[f]):
            for aug in AUGMENTS[1:]:
                pt, bt = point[f][tag], boot[f][tag]
                gp = {c: pt[(c, aug)] - pt[(c, 'none')] for c in CONDITIONS}       # per seed
                gb = {c: bt[(c, aug)] - bt[(c, 'none')] for c in CONDITIONS}       # bootstrap of seed mean
                gain_b, gain_d = float(gp['biased'].mean()), float(gp['debiased'].mean())
                frac = frac_lo = frac_hi = ''
                if abs(gain_b) >= args.min_gain:
                    frac = 1 - gain_d / gain_b
                    with np.errstate(divide='ignore', invalid='ignore'):
                        fb = 1 - gb['debiased'] / gb['biased']
                    frac_lo, frac_hi = (float(x) for x in np.nanpercentile(fb, [2.5, 97.5]))
                rows.append([f, tag, aug, gain_b, *ci(gb['biased'], gain_b)[1:3], int((gp['biased'] > 0).sum()),
                             gain_d, *ci(gb['debiased'], gain_d)[1:3], int((gp['debiased'] > 0).sum()),
                             frac, frac_lo, frac_hi])
    write('shortcut_fraction_ci.csv', ['family', 'tag', 'augment', 'gain_biased', 'gb_lo', 'gb_hi', 'gb_seeds_pos',
                                       'gain_debiased', 'gd_lo', 'gd_hi', 'gd_seeds_pos',
                                       'shortcut_fraction', 'frac_lo', 'frac_hi'], rows)

    # 3. Mean over unseen generators (each generator is an independent bootstrap)
    unseen = defaultdict(dict)  # f -> (model, fmt) -> (point per seed, boot)
    rows = []
    for f in families:
        for fmt, suffix in (('png', ''), ('jpeg', '_fakejpeg')):
            tags = [f'{g}{suffix}__clean' for g in UNSEEN if f'{g}{suffix}__clean' in point[f]]
            if len(tags) != len(UNSEEN):
                continue
            for model in sorted(point[f][tags[0]]):
                p = np.mean([point[f][t][model] for t in tags], 0)
                b = np.mean([boot[f][t][model] for t in tags], 0)
                unseen[f][(model, fmt)] = (p, b)
                rows.append([f, fmt, *model, *ci(b, float(p.mean()))[:3], float(p.std(ddof=1))])
    write('unseen_mean_ci.csv', ['family', 'fake_format', 'condition', 'augment', 'estimate', 'ci_lo', 'ci_hi',
                                 'seed_sd'], rows)

    # 4. Named paired contrasts: (description, family, point per seed, bootstrap)
    contrasts = []

    def add(desc, f, pa, ba, pb, bb):
        d = pa - pb
        contrasts.append([desc, f, *ci(ba - bb, float(d.mean())), f'{int((d > 0).sum())}/{len(d)} > 0'])

    for f in families:
        pt, bt = point[f], boot[f]
        for tag in sorted(t for t in pt if t.startswith(('orig__', 'fakejpeg__'))):
            m1, m0 = ('debiased', 'none'), ('biased', 'none')
            add(f'{tag}: debiased/none - biased/none', f, pt[tag][m1], bt[tag][m1], pt[tag][m0], bt[tag][m0])
        for c in CONDITIONS:
            for a in AUGMENTS:
                m = (c, a)
                add(f'SD1.4 clean: JPEG fakes - PNG fakes [{c}/{a}]', f, pt['fakejpeg__clean'][m],
                    bt['fakejpeg__clean'][m], pt['orig__clean'][m], bt['orig__clean'][m])
                if (m, 'png') in unseen[f]:
                    (pj, bj), (pp, bp) = unseen[f][(m, 'jpeg')], unseen[f][(m, 'png')]
                    add(f'unseen mean: JPEG fakes - PNG fakes [{c}/{a}]', f, pj, bj, pp, bp)
            for a in AUGMENTS[1:]:
                if (('debiased', 'none'), 'png') in unseen[f]:
                    for fmt in ('png', 'jpeg'):
                        (pa_, ba_), (p0, b0) = unseen[f][((c, a), fmt)], unseen[f][((c, 'none'), fmt)]
                        add(f'unseen mean ({fmt} fakes): {c}/{a} - {c}/none', f, pa_, ba_, p0, b0)
        if (('debiased', 'none'), 'png') in unseen[f]:
            for fmt in ('png', 'jpeg'):
                (pd, bd), (pb, bb) = unseen[f][(('debiased', 'none'), fmt)], unseen[f][(('biased', 'none'), fmt)]
                add(f'unseen mean ({fmt} fakes): debiased/none - biased/none', f, pd, bd, pb, bb)
    names = list(families)
    for i, fa in enumerate(names):
        for fb in names[i + 1:]:
            for c in CONDITIONS:
                for fmt in ('png', 'jpeg'):
                    key = ((c, 'none'), fmt)
                    if key in unseen[fa] and key in unseen[fb]:
                        (pa, ba), (pb, bb) = unseen[fa][key], unseen[fb][key]
                        add(f'unseen mean ({fmt} fakes), {c}/none: {fa} - {fb}', f'{fa} vs {fb}', pa, ba, pb, bb)
    write('contrasts.csv', ['contrast', 'family', 'estimate', 'ci_lo', 'ci_hi', 'p_boot', 'seeds'], contrasts)
    print(f'Wrote {args.out}/balanced_acc_ci.csv, shortcut_fraction_ci.csv, unseen_mean_ci.csv, contrasts.csv')


if __name__ == '__main__':
    main()
