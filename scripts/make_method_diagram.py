"""Method overview diagram for the report.  python3 scripts/make_method_diagram.py reports/figures/fig0_method.png"""
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402

INK, MUTED, BLUE, ORANGE, PALE, LINE = '#191919', '#555555', '#257de0', '#f47230', '#f3f1ea', '#9a9a9a'
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.set_xlim(0, 100)
ax.set_ylim(0, 35)
ax.axis('off')


def box(x, y, w, h, title, lines, edge=LINE, fill='white', tcolor=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=1.2', fc=fill, ec=edge, lw=1.4))
    ax.text(x + w / 2, y + h - 2.2, title, ha='center', va='top', fontsize=8.6, fontweight='bold', color=tcolor)
    ax.text(x + w / 2, y + h - 5.6, '\n'.join(lines), ha='center', va='top', fontsize=7.2, color=MUTED, linespacing=1.35)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=10, lw=1.2, color=MUTED))


# 1. data
box(0.5, 14, 16.5, 17, 'GenImage SD v1.4', ['real: ImageNet JPEG', 'AI: 512×512 PNG', '', '336k images,', 'audited & cleaned'])
arrow(17.5, 22.5, 20, 22.5)
# 2. debiasing filter
box(20, 14, 16, 17, 'Shared filters', ['both sides ≥ 224 px', 'crop 224, never resize', 'drop grayscale/CMYK', '', '278k train, 31k dev,', '11.8k test'])
arrow(36.5, 26, 39.5, 29)
arrow(36.5, 19, 39.5, 16)
# 3. two conditions
box(39.5, 24.5, 15, 9, 'Biased', ['AI images kept as PNG'], edge=BLUE, tcolor=BLUE)
box(39.5, 11.5, 15, 9, 'Debiased', ['AI images re-saved as', 'JPEG Q96, 4:4:4'], edge=ORANGE, tcolor=ORANGE)
arrow(55, 29, 58, 25.5)
arrow(55, 16, 58, 19.5)
# 4. training
box(58, 11.5, 19, 22, 'Train 72 models', ['augmentations: none, JPEG,', 'blur+resize+noise, all', '× 3 seeds, for each of:', '', 'ResNet-18 (fine-tuned)', 'CLIP ViT-L/14 probe', 'DINOv2 ViT-L/14 probe'])
arrow(77.5, 22.5, 80.5, 22.5)
# 5. evaluation
box(80.5, 11.5, 19, 22, 'Test every model', ['SD v1.4 test: clean +', 'JPEG Q95/75/50, WebP,', 'blur, resize, noise', '', '7 unseen generators', '', 'AI images as PNG and', 'as JPEG (shortcut test)'])
# metric strip
ax.add_patch(FancyBboxPatch((19.5, 1.5), 80, 6, boxstyle='round,pad=0.25,rounding_size=1.2', fc=PALE, ec=PALE))
ax.text(59.5, 4.5, 'Balanced accuracy · AUC  |  shortcut fraction = 1 − gain(debiased) / gain(biased)  |  '
        '95% bootstrap CIs, 3 seeds', ha='center', va='center', fontsize=7.6, color=INK)
plt.savefig(sys.argv[1] if len(sys.argv) > 1 else 'fig0_method.png', dpi=220, bbox_inches='tight', facecolor='white')
