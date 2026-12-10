"""Explicit AP and trapezoidal PR-AUC, using continuous window scores."""
import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score


def ranking_metrics(scores, labels):
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels)
    if scores.ndim != 1 or scores.shape != labels.shape:
        raise ValueError('Score/label shape mismatch')
    if not np.isfinite(scores).all() or not np.isin(labels, [-1, 0, 1]).all():
        raise ValueError('Nonfinite scores or invalid labels')
    known = labels != -1
    if np.unique(labels[known]).size != 2:
        return dict(roc_auc=float('nan'), ap=float('nan'), pr_auc=float('nan'),
                    pr_auc_trapezoid=float('nan'))
    y, s = labels[known], scores[known]
    precision, recall, _ = precision_recall_curve(y, s)
    ap = float(average_precision_score(y, s))
    return dict(roc_auc=float(roc_auc_score(y, s)), ap=ap,
                pr_auc=ap,  # Historical alias; never silently change its meaning.
                pr_auc_trapezoid=float(auc(recall, precision)))
