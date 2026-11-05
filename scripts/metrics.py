"""Detection metrics in numpy (label 1 = AI-generated, score = P(AI))."""
import numpy as np


def roc_auc(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    pos, neg = labels == 1, labels == 0
    if not pos.any() or not neg.any():
        return float('nan')
    order = np.argsort(scores, kind='mergesort')
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    # average ranks for ties
    _, first, counts = np.unique(sorted_scores, return_index=True, return_counts=True)
    avg = first + (counts + 1) / 2.0
    ranks[order] = np.repeat(avg, counts)
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))


def tpr_at_fpr(labels, scores, fpr=0.01):
    """TPR when the threshold is set so that at most `fpr` of real images are flagged."""
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    real, fake = scores[labels == 0], scores[labels == 1]
    if len(real) == 0 or len(fake) == 0:
        return float('nan')
    threshold = np.quantile(real, 1 - fpr, method='higher')
    return float((fake > threshold).mean())


def summarize(labels, scores, threshold=0.5):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    predicted = scores >= threshold
    real_acc = float((~predicted[labels == 0]).mean()) if (labels == 0).any() else float('nan')
    fake_acc = float(predicted[labels == 1].mean()) if (labels == 1).any() else float('nan')
    return {'n': int(len(labels)), 'auc': roc_auc(labels, scores), 'acc': float((predicted == (labels == 1)).mean()),
            'balanced_acc': float(np.nanmean([real_acc, fake_acc])), 'real_acc': real_acc, 'fake_acc': fake_acc,
            'tpr_at_1pct_fpr': tpr_at_fpr(labels, scores, 0.01)}
