"""Aggregate robustness results across seeds and compute shortcut fractions.

Reads runs/resnet18/<condition>_<augment>_s<seed>/robustness/<base>__<distortion>.json written by
eval_distortions.py and writes:
    <out>/robustness_long.csv   one row per run x base x distortion (all metrics)
    <out>/robustness_mean.csv   mean / std over seeds
    <out>/shortcut_fraction.csv per (base, distortion, augment):
        gain_c   = metric(c, augment) - metric(c, none)      for c in {biased, debiased}, per seed
        fraction = 1 - gain_debiased / gain_biased             (on seed-mean gains)
    A fraction near 1: the augmentation's gain on biased data was mostly shortcut removal.
    Near 0: the gain survives debiasing, i.e. genuine robustness. Undefined when gain_biased ~ 0.

    python scripts/summarize_results.py --runs-root runs/resnet18 --metric balanced_acc
"""
import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

RUN = re.compile(r'^(biased|debiased)_(none|jpeg|blur_resize_noise|all)_s(\d+)$')
METRICS = ('auc', 'acc', 'balanced_acc', 'real_acc', 'fake_acc', 'tpr_at_1pct_fpr')


def mean_std(values):
    return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs-root', type=Path, default=Path('runs/resnet18'))
    parser.add_argument('--out', type=Path, default=Path('reports/resnet18'))
    parser.add_argument('--metric', choices=METRICS, default='balanced_acc')
    parser.add_argument('--min-gain', type=float, default=0.005, help='Report fraction only if |gain_biased| >= this')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for run in sorted(args.runs_root.iterdir()):
        match = RUN.match(run.name)
        if not match or not (run / 'robustness').is_dir():
            continue
        condition, augment, seed = match.group(1), match.group(2), int(match.group(3))
        for path in sorted((run / 'robustness').glob('*.json')):
            m = json.loads(path.read_text())
            rows.append({'condition': condition, 'augment': augment, 'seed': seed, 'base': m['base'],
                         'distortion': m['distortion'], **{k: m[k] for k in METRICS}})
    if not rows:
        raise SystemExit(f'No robustness results under {args.runs_root}')
    keys = ['condition', 'augment', 'seed', 'base', 'distortion', *METRICS]
    with (args.out / 'robustness_long.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        writer.writerows(rows)

    groups = defaultdict(dict)  # (cond, aug, base, dist) -> {seed: row}
    for r in rows:
        groups[(r['condition'], r['augment'], r['base'], r['distortion'])][r['seed']] = r
    with (args.out / 'robustness_mean.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['condition', 'augment', 'base', 'distortion', 'n_seeds',
                         *[f'{k}_{s}' for k in METRICS for s in ('mean', 'std')]])
        for key in sorted(groups):
            seeds = groups[key]
            writer.writerow([*key, len(seeds), *[f'{v:.5f}' for k in METRICS
                                                 for v in mean_std([r[k] for r in seeds.values()])]])

    metric = args.metric
    with (args.out / 'shortcut_fraction.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['metric', 'base', 'distortion', 'augment', 'n_seeds', 'gain_biased', 'gain_biased_std',
                         'gain_debiased', 'gain_debiased_std', 'shortcut_fraction'])
        for base, dist in sorted({(k[2], k[3]) for k in groups}):
            for augment in ('jpeg', 'blur_resize_noise', 'all'):
                gains = {}
                for c in ('biased', 'debiased'):
                    aug, none = groups.get((c, augment, base, dist), {}), groups.get((c, 'none', base, dist), {})
                    seeds = sorted(set(aug) & set(none))  # pair by seed
                    gains[c] = [aug[s][metric] - none[s][metric] for s in seeds]
                if not gains['biased'] or not gains['debiased']:
                    continue
                gb, gb_sd = mean_std(gains['biased'])
                gd, gd_sd = mean_std(gains['debiased'])
                fraction = f'{1 - gd / gb:.3f}' if abs(gb) >= args.min_gain else ''
                writer.writerow([metric, base, dist, augment, min(len(gains['biased']), len(gains['debiased'])),
                                 f'{gb:.5f}', f'{gb_sd:.5f}', f'{gd:.5f}', f'{gd_sd:.5f}', fraction])

    # Console view: metric per distortion, seed-mean, for each base.
    dists = sorted({k[3] for k in groups}, key=lambda d: (d != 'clean', d))
    for base in sorted({k[2] for k in groups}):
        print(f'\n{metric} (seed mean), base={base}')
        print(f'{"run":32s}' + ''.join(f'{d:>12s}' for d in dists))
        for c in ('biased', 'debiased'):
            for a in ('none', 'jpeg', 'blur_resize_noise', 'all'):
                cells = [groups.get((c, a, base, d)) for d in dists]
                if any(cells):
                    print(f'{c + "/" + a:32s}' + ''.join(
                        f'{statistics.fmean(r[metric] for r in g.values()):12.4f}' if g else f'{"-":>12s}' for g in cells))
    print(f'\nWrote {args.out}/robustness_long.csv, robustness_mean.csv, shortcut_fraction.csv')


if __name__ == '__main__':
    main()
