"""Compare finished runs on the same 749 patients: AUC table, paired bootstrap differences, ROC figure.

Usage (from the 1projectfinal folder):
    .venv\\Scripts\\python.exe scripts\\compare_runs.py whole_v1 center_v1 random_v1
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load(runs):
    base = pd.read_csv(ROOT / 'results' / 'clinical_baseline' / 'oof_predictions.csv')
    d = base[['patient_id', 'luminal', 'prob_age_and_lesion_type']].rename(
        columns={'prob_age_and_lesion_type': 'clinical'})
    for r in runs:
        p = pd.read_csv(ROOT / 'results' / r / 'test_predictions_patient.csv')[['patient_id', 'prob']]
        d = d.merge(p.rename(columns={'prob': r}), on='patient_id')
    return d


def paired_diff(y, a, b, n_boot=2000, seed=0):
    """AUC(a) - AUC(b) with a paired percentile bootstrap over patients; two-sided p from the bootstrap."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        diffs.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    diffs = np.array(diffs)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return roc_auc_score(y, a) - roc_auc_score(y, b), *np.percentile(diffs, [2.5, 97.5]), min(p, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--out', default='comparison_v1')
    a = ap.parse_args()
    out = ROOT / 'results' / a.out
    out.mkdir(parents=True, exist_ok=True)

    d = load(a.runs)
    y = d.luminal.values
    cols = ['clinical'] + a.runs
    rows = []
    for c in cols:
        m = json.loads((ROOT / 'results' / c / 'metrics.json').read_text())['pooled'] if c != 'clinical' else None
        row = {'model': c, 'auc': roc_auc_score(y, d[c])}
        if m:
            row.update(auc_lo=m['auc_lo'], auc_hi=m['auc_hi'], sens=m['sens'], spec=m['spec'], bal_acc=m['bal_acc'])
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out / 'auc_table.csv', index=False)
    print(table.round(3).to_string(index=False))

    pairs = [(r, 'clinical') for r in a.runs] + [(x, z) for i, x in enumerate(a.runs) for z in a.runs[i + 1:]]
    diffs = pd.DataFrame([(x, z, *paired_diff(y, d[x].values, d[z].values)) for x, z in pairs],
                         columns=['a', 'b', 'auc_diff', 'lo', 'hi', 'p_boot'])
    diffs.to_csv(out / 'paired_differences.csv', index=False)
    print('\nPaired bootstrap AUC differences (a - b):')
    print(diffs.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    for c in cols:
        fpr, tpr, _ = roc_curve(y, d[c])
        ax.plot(fpr, tpr, lw=1.6, ls='--' if c == 'clinical' else '-', label=f'{c} (AUC {roc_auc_score(y, d[c]):.3f})')
    ax.plot([0, 1], [0, 1], color='grey', lw=0.8, ls=':')
    ax.set(xlabel='1 - specificity', ylabel='sensitivity', title='Luminal vs non-Luminal (CMMD, 749 patients)')
    ax.legend(loc='lower right', fontsize=8)
    fig.tight_layout()
    fig.savefig(out / 'roc.png', dpi=200)
    print(f'\nsaved {out / "roc.png"}')


if __name__ == '__main__':
    main()
