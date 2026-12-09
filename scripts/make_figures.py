"""Report figures from the CSVs written by bootstrap_ci.py (needs matplotlib; runs anywhere).

    python scripts/make_figures.py --stats reports/stats --out reports/figures

Writes PNG (200 dpi) and PDF for:
    fig1_jpeg_quality      balanced accuracy vs JPEG quality, per family (RQ1)
    fig2_shortcut_gains    JPEG-augmentation gain on biased vs debiased data, with shortcut fraction (RQ1)
    fig3_rq2_distortions   debiased models: each augmentation under each distortion (RQ2)
    fig4_cross_generator   balanced accuracy per unseen generator, PNG fakes (generalization)
    fig5_png_vs_jpeg       unseen-generator mean, PNG vs JPEG fakes (shortcut on unseen generators)
Error bars / bands: 95% stratified image-bootstrap CIs of the 3-seed mean.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms  # noqa: E402,F401
import matplotlib.figure  # noqa: E402

# Validated categorical slots (light mode), fixed order; text stays in neutral inks.
S1, S2, S3, S4 = '#257de0', '#f47230', '#00b894', '#f2a600'
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
FAMILIES = {'resnet18': 'ResNet-18 (fine-tuned)', 'clip': 'CLIP ViT-L/14 probe', 'dinov2': 'DINOv2 ViT-L/14 probe'}
AUG_LABEL = {'none': 'none', 'jpeg': 'JPEG', 'blur_resize_noise': 'blur+resize+noise', 'all': 'all'}
GENS = [('orig', 'SD v1.4\n(train gen)'), ('sd15', 'SD v1.5'), ('wukong', 'Wukong'), ('midjourney', 'Midjourney'),
        ('glide', 'GLIDE'), ('vqdm', 'VQDM'), ('adm', 'ADM'), ('biggan', 'BigGAN')]
DIST_LABEL = {'clean': 'clean', 'jpeg_q95': 'JPEG Q95', 'jpeg_q75': 'JPEG Q75', 'jpeg_q50': 'JPEG Q50',
              'webp_q75': 'WebP Q75', 'blur_s1': 'blur σ1', 'blur_s2': 'blur σ2', 'resize_0.5': 'resize ½',
              'noise_s5': 'noise σ5'}

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': TEXT2, 'axes.labelcolor': TEXT,
    'xtick.color': TEXT2, 'ytick.color': TEXT2, 'text.color': TEXT, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
    'axes.axisbelow': True, 'legend.frameon': False, 'axes.titlesize': 10, 'axes.titleweight': 'bold',
})


def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def save(fig, out, name):
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'{name}.{ext}', dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'wrote {out}/{name}.png/.pdf')


def err(est, lo, hi):
    return np.array([np.asarray(est) - np.asarray(lo), np.asarray(hi) - np.asarray(est)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stats', type=Path, default=Path('reports/stats'))
    parser.add_argument('--out', type=Path, default=Path('reports/figures'))
    parser.add_argument('--slides', action='store_true', help='Larger text and no figure captions, for slides')
    parser.add_argument('--no-captions', action='store_true', help='No figure captions (the document adds its own)')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.slides:
        plt.rcParams.update({'font.size': 12.5, 'axes.titlesize': 14, 'legend.fontsize': 12})
        matplotlib.figure.Figure.suptitle = lambda self, *a, **k: None
    if args.no_captions:
        plt.rcParams.update({'font.size': 10})
        matplotlib.figure.Figure.suptitle = lambda self, *a, **k: None
    acc = {(r['family'], r['tag'], r['condition'], r['augment']): tuple(float(r[k]) for k in ('estimate', 'ci_lo', 'ci_hi'))
           for r in read(args.stats / 'balanced_acc_ci.csv')}
    fams = [f for f in FAMILIES if any(k[0] == f for k in acc)]

    # Fig 1: JPEG quality sweep
    qs = ['clean', 'jpeg_q95', 'jpeg_q75', 'jpeg_q50']
    lines = [(('biased', 'none'), S1, '-', 'o'), (('debiased', 'none'), S2, '-', 's'),
             (('biased', 'jpeg'), S1, '--', 'o'), (('debiased', 'jpeg'), S2, '--', 's')]
    fig, axes = plt.subplots(1, len(fams), figsize=(3.3 * len(fams), 3.1), sharey=True)
    for ax, f in zip(np.atleast_1d(axes), fams):
        x = np.arange(len(qs))
        for model, color, ls, mk in lines:
            v = np.array([acc[(f, f'orig__{q}', *model)] for q in qs])
            ax.fill_between(x, v[:, 1], v[:, 2], color=color, alpha=0.15, linewidth=0)
            ax.plot(x, v[:, 0], color=color, ls=ls, marker=mk, ms=4.5, lw=2,
                    label=f'{model[0]} / aug {AUG_LABEL[model[1]]}', mec='white', mew=0.8)
        ax.set_xticks(x, ['PNG\n(clean)', 'Q95', 'Q75', 'Q50'])
        ax.set_title(FAMILIES[f])
        ax.set_ylim(0.45, 1.01)
    np.atleast_1d(axes)[0].set_ylabel('balanced accuracy (SD v1.4 test)')
    fig.legend(*np.atleast_1d(axes)[0].get_legend_handles_labels(), loc='upper center', ncol=4,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle('Fig. 1  Test-time JPEG compression of AI images: color = training data, dashes = JPEG augmentation',
                 fontsize=9, color=TEXT2, y=1.02)
    save(fig, args.out, 'fig1_jpeg_quality')

    # Fig 2: gains on biased vs debiased data for the JPEG augmentation
    sf = {(r['family'], r['tag'], r['augment']): r for r in read(args.stats / 'shortcut_fraction_ci.csv')}
    dists = ['jpeg_q95', 'jpeg_q75', 'jpeg_q50', 'webp_q75', 'blur_s2', 'resize_0.5', 'noise_s5']
    fig, axes = plt.subplots(len(fams), 1, figsize=(7.2, 2.3 * len(fams)), sharex=True, sharey=True)
    for ax, f in zip(np.atleast_1d(axes), fams):
        rows = [sf[(f, f'orig__{d}', 'jpeg')] for d in dists]
        x, w = np.arange(len(dists)), 0.36
        for i, (c, color, lab) in enumerate((('gb', S1, 'gain when trained on biased data'),
                                             ('gd', S2, 'gain when trained on debiased data'))):
            key = 'gain_biased' if c == 'gb' else 'gain_debiased'
            est = np.array([float(r[key]) for r in rows])
            e = err(est, [float(r[f'{c}_lo']) for r in rows], [float(r[f'{c}_hi']) for r in rows])
            ax.bar(x + (i - 0.5) * (w + 0.02), est, w, color=color, label=lab, yerr=e,
                   error_kw={'ecolor': TEXT2, 'lw': 1, 'capsize': 2})
        for xi, r in zip(x, rows):
            frac = float(r['shortcut_fraction']) if r['shortcut_fraction'] else None
            if frac is None or abs(float(r['gain_biased'])) < 0.02:
                txt = '–'  # gain too small for a meaningful fraction
            else:
                txt = f'{frac:.2f}' if frac >= 0 else '<0'
            ax.text(xi, 1.0, txt, ha='center', va='bottom', fontsize=7.5, color=TEXT,
                    transform=matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes))
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_ylabel('Δ balanced acc')
        ax.set_title(f'{FAMILIES[f]}', loc='left', pad=16)
    np.atleast_1d(axes)[-1].set_xticks(np.arange(len(dists)), [DIST_LABEL[d] for d in dists])
    np.atleast_1d(axes)[0].legend(loc='upper right', fontsize=8)
    fig.suptitle('Fig. 2  Gain from JPEG augmentation vs. none. Numbers above bars: shortcut fraction = 1 − gain_debiased / gain_biased\n(– = gain on biased data under 2 points, fraction not meaningful)',
                 fontsize=9, color=TEXT2, y=1.0)
    fig.tight_layout()
    save(fig, args.out, 'fig2_shortcut_gains')

    # Fig 3: RQ2, debiased models only
    dists3 = ['clean', 'blur_s1', 'blur_s2', 'resize_0.5', 'noise_s5', 'jpeg_q50', 'webp_q75']
    colors = {'none': S1, 'jpeg': S2, 'blur_resize_noise': S3, 'all': S4}
    fig, axes = plt.subplots(len(fams), 1, figsize=(7.2, 2.3 * len(fams)), sharex=True)
    for ax, f in zip(np.atleast_1d(axes), fams):
        x, w = np.arange(len(dists3)), 0.2
        for i, a in enumerate(colors):
            v = np.array([acc[(f, f'orig__{d}', 'debiased', a)] for d in dists3])
            ax.bar(x + (i - 1.5) * (w + 0.01), v[:, 0], w, color=colors[a], label=f'aug {AUG_LABEL[a]}',
                   yerr=err(*v.T), error_kw={'ecolor': TEXT2, 'lw': 0.8, 'capsize': 1.5})
        ax.set_ylim(0.45, 1.02)
        ax.set_ylabel('balanced acc')
        ax.set_title(FAMILIES[f], loc='left')
    np.atleast_1d(axes)[-1].set_xticks(np.arange(len(dists3)), [DIST_LABEL[d] for d in dists3])
    np.atleast_1d(axes)[0].legend(ncol=4, loc='lower left', fontsize=8, bbox_to_anchor=(0, 1.08))
    fig.suptitle('Fig. 3  Debiased training data: effect of each augmentation under each test distortion (SD v1.4)',
                 fontsize=9, color=TEXT2, y=1.04)
    fig.tight_layout()
    save(fig, args.out, 'fig3_rq2_distortions')

    # Fig 4: cross-generator heatmap (PNG fakes)
    models = [(c, a) for c in ('biased', 'debiased') for a in AUG_LABEL]
    fig, axes = plt.subplots(1, len(fams), figsize=(4.0 * len(fams), 3.6), sharey=True)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list('blue', ['#ffffff', '#cce3fd', '#6aabf1', '#1757ac', '#0e3d7e'])
    for ax, f in zip(np.atleast_1d(axes), fams):
        m = np.array([[acc[(f, f'{g}__clean', *mod)][0] for g, _ in GENS] for mod in models])
        im = ax.imshow(m, cmap=cmap, vmin=0.5, vmax=1.0, aspect='auto')
        for (i, j), v in np.ndenumerate(m):
            ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=6.8, color='white' if v > 0.8 else TEXT)
        ax.set_xticks(range(len(GENS)), [g for _, g in GENS], rotation=60, ha='right', fontsize=7.5)
        ax.set_yticks(range(len(models)), [f'{c}/{AUG_LABEL[a]}' for c, a in models], fontsize=7.5)
        ax.axhline(3.5, color='white', lw=2)
        ax.grid(False)
        ax.set_title(FAMILIES[f])
    fig.colorbar(im, ax=axes, shrink=0.8, label='balanced accuracy (0.5 = chance)')
    fig.suptitle('Fig. 4  Generalization to unseen generators (AI images in original PNG format), mean of 3 seeds',
                 fontsize=9, color=TEXT2, y=1.02)
    save(fig, args.out, 'fig4_cross_generator')

    # Fig 5: unseen mean, PNG vs JPEG fakes (dumbbell)
    um = {(r['family'], r['fake_format'], r['condition'], r['augment']): tuple(float(r[k]) for k in ('estimate', 'ci_lo', 'ci_hi'))
          for r in read(args.stats / 'unseen_mean_ci.csv')}
    fig, axes = plt.subplots(1, len(fams), figsize=(3.4 * len(fams), 3.4), sharey=True)
    for ax, f in zip(np.atleast_1d(axes), fams):
        y = np.arange(len(models))[::-1]
        for fmt, color, mk, lab in (('png', S1, 'o', 'AI images as PNG'), ('jpeg', S2, 's', 'AI images as JPEG Q96')):
            v = np.array([um[(f, fmt, *mod)] for mod in models])
            ax.errorbar(v[:, 0], y, xerr=err(*v.T), fmt=mk, color=color, ms=5, mec='white', mew=0.8,
                        ecolor=color, elinewidth=1.2, capsize=0, label=lab, zorder=3)
        p = np.array([um[(f, 'png', *mod)][0] for mod in models])
        j = np.array([um[(f, 'jpeg', *mod)][0] for mod in models])
        ax.hlines(y, np.minimum(p, j), np.maximum(p, j), color=TEXT2, lw=1, zorder=2)
        ax.set_yticks(y, [f'{c}/{AUG_LABEL[a]}' for c, a in models], fontsize=7.5)
        ax.axhline(3.5, color=GRID, lw=1.5)
        ax.set_xlim(0.6, 0.95)
        ax.set_xticks([0.6, 0.7, 0.8, 0.9])
        ax.set_xlabel('mean balanced acc, 7 unseen generators')
        ax.set_title(FAMILIES[f])
    fig.legend(*np.atleast_1d(axes)[0].get_legend_handles_labels(), loc='lower center', ncol=2, fontsize=8,
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle('Fig. 5  Same unseen-generator images, AI images re-saved as JPEG: a format shortcut shows as a leftward jump',
                 fontsize=9, color=TEXT2, y=1.02)
    fig.tight_layout()
    save(fig, args.out, 'fig5_png_vs_jpeg')


if __name__ == '__main__':
    main()
