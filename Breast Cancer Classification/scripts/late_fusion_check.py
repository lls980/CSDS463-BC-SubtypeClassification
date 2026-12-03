"""Quick check before training a fusion model: do two finished runs carry complementary information?

Averages the out-of-fold patient predictions of pairs of runs (no training). Probabilities are first turned into
within-fold percentile ranks, because each fold is a different model with its own calibration.
An ensemble of any two models gains a little just from averaging out noise, so the whole + heatmap ROI pair is
compared with whole + centre crop and whole + random crop as controls.

Usage (from the 1projectfinal folder):
    .venv\\Scripts\\python.exe scripts\\late_fusion_check.py
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

from compare_runs import ROOT, paired_diff


def load_ranks(runs):
    d = None
    for r in runs:
        p = pd.read_csv(ROOT / 'results' / r / 'test_predictions_patient.csv')
        p[r] = p.groupby('fold')['prob'].rank(pct=True)
        p = p[['patient_id', 'luminal', 'fold', r]]
        d = p if d is None else d.merge(p.drop(columns=['luminal', 'fold']), on='patient_id')
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='whole_v1')
    ap.add_argument('--partners', nargs='+', default=['roi_box_max_v1', 'roi_peak_max_v1', 'center_v1', 'random_v1'])
    ap.add_argument('--out', default='comparison_roi_v1')
    a = ap.parse_args()

    d = load_ranks([a.base] + a.partners)
    y = d.luminal.values
    rows, diffs = [], []
    for p in a.partners:
        avg = (d[a.base] + d[p]) / 2
        rows.append({'pair': f'{a.base} + {p}', 'auc_base': roc_auc_score(y, d[a.base]),
                     'auc_partner': roc_auc_score(y, d[p]), 'auc_avg': roc_auc_score(y, avg),
                     'spearman_r': d[a.base].corr(d[p], method='spearman')})
        diffs.append((f'avg({p})', a.base, *paired_diff(y, avg.values, d[a.base].values)))
        d[f'avg_{p}'] = avg
    t = pd.DataFrame(rows)
    print(t.round(3).to_string(index=False))

    roi = [p for p in a.partners if p.startswith('roi')]
    ctrl = [p for p in a.partners if not p.startswith('roi')]
    for r in roi:
        for c in ctrl:
            diffs.append((f'avg({r})', f'avg({c})', *paired_diff(y, d[f'avg_{r}'].values, d[f'avg_{c}'].values)))
    diffs = pd.DataFrame(diffs, columns=['a', 'b', 'auc_diff', 'lo', 'hi', 'p_boot'])
    print('\nPaired bootstrap AUC differences (a - b):')
    print(diffs.round(3).to_string(index=False))

    out = ROOT / 'results' / a.out
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / 'late_fusion_check.csv', index=False)
    diffs.to_csv(out / 'late_fusion_check_diffs.csv', index=False)
    print(f'\nsaved {out}')


if __name__ == '__main__':
    main()
