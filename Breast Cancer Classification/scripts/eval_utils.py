"""Shared evaluation helpers: AUC with patient-level bootstrap CI and threshold metrics."""
import numpy as np
from sklearn.metrics import roc_auc_score, confusion_matrix


def bootstrap_auc_ci(y, p, n_boot=2000, seed=0, alpha=0.05):
    """Percentile bootstrap CI of the AUC (resampling patients)."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = np.percentile(aucs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def summarize(y, p, threshold=0.5):
    """AUC (+95% CI), and sensitivity / specificity / balanced accuracy at a threshold. Positive class = 1."""
    y, p = np.asarray(y).astype(int), np.asarray(p)
    auc = roc_auc_score(y, p)
    lo, hi = bootstrap_auc_ci(y, p)
    tn, fp, fn, tp = confusion_matrix(y, (p >= threshold).astype(int), labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else float('nan')
    spec = tn / (tn + fp) if tn + fp else float('nan')
    return {'auc': auc, 'auc_lo': lo, 'auc_hi': hi, 'sens': sens, 'spec': spec,
            'bal_acc': (sens + spec) / 2, 'n': len(y), 'n_pos': int(y.sum())}


def fmt(m):
    return (f"AUC {m['auc']:.3f} [{m['auc_lo']:.3f}-{m['auc_hi']:.3f}]  "
            f"sens {m['sens']:.3f}  spec {m['spec']:.3f}  bal-acc {m['bal_acc']:.3f}  (n={m['n']}, pos={m['n_pos']})")
