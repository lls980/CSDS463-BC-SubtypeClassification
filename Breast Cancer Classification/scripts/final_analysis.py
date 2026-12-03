"""Final analysis on the finished runs (no training): clinical + image fusion, error analysis by subtype and lesion
type, summary table and ROC figure.

1. Clinical + image: logistic regression on [image score, age, lesion type], fitted on 4 folds and applied to the
   5th (same folds as everything else). The image score is the within-fold percentile rank of the out-of-fold image
   prediction, because each fold is a different CNN with its own calibration.
2. Error analysis: how the image score differs between the four subtypes and how well it separates Luminal from
   non-Luminal within each lesion type.
3. Summary table (AUC + bootstrap CI, balanced accuracy) and ROC curves of the main models.

Usage (from the 1projectfinal folder):
    .venv\\Scripts\\python.exe scripts\\final_analysis.py
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

from compare_runs import ROOT, paired_diff  # noqa: E402
from eval_utils import bootstrap_auc_ci, summarize  # noqa: E402

OUT = ROOT / 'results' / 'final'
RUNS = {  # run -> label used in tables and figures
    'center_v1': 'Centre crop (control)',
    'random_v1': 'Random crop (control)',
    'whole_v1': 'Whole image',
    'roi_peak_max_v1': 'Heatmap ROI, 448 px at peak',
    'roi_box_max_v1': 'Heatmap ROI, box + margin',
    'fusion_box_max_v1': 'Whole + ROI, joint fusion',
    'fusion_frozen_v1': 'Whole + ROI, frozen-branch fusion',
}
MAIN = 'fusion_frozen_v1'


def load():
    d = pd.read_csv(ROOT / 'results' / 'clinical_baseline' / 'oof_predictions.csv')
    d = d.rename(columns={'prob_age_and_lesion_type': 'clinical'})
    for r in RUNS:
        p = pd.read_csv(ROOT / 'results' / r / 'test_predictions_patient.csv')
        p[f'{r}_rank'] = p.groupby('fold')['prob'].rank(pct=True)
        d = d.merge(p[['patient_id', 'prob', f'{r}_rank']].rename(columns={'prob': r}), on='patient_id')
    return d


def clinical_plus_image(d, run):
    feats = [f'{run}_rank', 'age', 'abnormality']
    pre = ColumnTransformer([('num', StandardScaler(), feats[:2]), ('cat', OneHotEncoder(), ['abnormality'])])
    model = make_pipeline(pre, LogisticRegression(class_weight='balanced', max_iter=1000))
    prob, coefs = np.zeros(len(d)), []
    for k in sorted(d.fold.unique()):
        tr, te = d.fold != k, d.fold == k
        model.fit(d.loc[tr, feats], d.loc[tr, 'luminal'])
        prob[te.values] = model.predict_proba(d.loc[te, feats])[:, 1]
        coefs.append(model[-1].coef_[0])
    names = model[0].get_feature_names_out()
    return prob, pd.Series(np.mean(coefs, 0), index=names)


def auc_ci(y, s):
    if len(np.unique(y)) < 2:
        return np.nan, np.nan, np.nan
    return (roc_auc_score(y, s), *bootstrap_auc_ci(y, s))


def error_analysis(d, run):
    s, rows = d[f'{run}_rank'], []
    lum = d.luminal == 1
    for st, g in d.groupby('subtype'):
        # AUC of this subtype against the whole opposite class
        other = d[~lum] if g.luminal.iloc[0] == 1 else d[lum]
        both = pd.concat([g, other])
        auc, lo, hi = auc_ci(both.luminal, s[both.index])
        rows.append({'group': 'subtype', 'value': st, 'n': len(g), 'luminal_rate': g.luminal.mean(),
                     'mean_score': s[g.index].mean(), 'auc_vs_other_class': auc, 'lo': lo, 'hi': hi})
    for ab, g in d.groupby('abnormality'):
        auc, lo, hi = auc_ci(g.luminal, s[g.index])
        rows.append({'group': 'lesion type', 'value': ab, 'n': len(g), 'luminal_rate': g.luminal.mean(),
                     'mean_score': s[g.index].mean(), 'auc_vs_other_class': auc, 'lo': lo, 'hi': hi})
    for name, m in [('< 50', d.age < 50), ('>= 50', d.age >= 50)]:
        g = d[m]
        auc, lo, hi = auc_ci(g.luminal, s[g.index])
        rows.append({'group': 'age', 'value': name, 'n': len(g), 'luminal_rate': g.luminal.mean(),
                     'mean_score': s[g.index].mean(), 'auc_vs_other_class': auc, 'lo': lo, 'hi': hi})
    return pd.DataFrame(rows).assign(model=run)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    y = d.luminal.values

    # 1. clinical + image
    lines = []
    for r in ['whole_v1', MAIN]:
        d[f'clin+{r}'], coef = clinical_plus_image(d, r)
        lines.append(f'clinical + {r}: mean LR coefficients (standardised)\n{coef.round(3).to_string()}')
        for b in [r, 'clinical']:
            diff = paired_diff(y, d[f'clin+{r}'].values, d[b].values)
            lines.append(f'  clin+{r} - {b}: {diff[0]:+.3f} [{diff[1]:+.3f}, {diff[2]:+.3f}], p = {diff[3]:.3f}')
    for a, b in [(MAIN, 'whole_v1'), (MAIN, 'clinical'), (MAIN, 'roi_box_max_v1'), (MAIN, 'center_v1')]:
        diff = paired_diff(y, d[a].values, d[b].values)
        lines.append(f'{a} - {b}: {diff[0]:+.3f} [{diff[1]:+.3f}, {diff[2]:+.3f}], p = {diff[3]:.3f}')
    (OUT / 'clinical_image_fusion.txt').write_text('\n'.join(lines))
    print('\n'.join(lines))

    # 2. summary table
    labels = {'clinical': 'Clinical (age + lesion type)', **RUNS,
              'clin+whole_v1': 'Clinical + whole image', f'clin+{MAIN}': 'Clinical + frozen-branch fusion'}
    rows = []
    for c, lab in labels.items():
        mf = ROOT / 'results' / c / 'metrics.json'
        m = json.loads(mf.read_text())['pooled'] if c in RUNS else summarize(y, d[c])
        rows.append({'model': lab, 'run': c, **{k: m[k] for k in ['auc', 'auc_lo', 'auc_hi', 'sens', 'spec', 'bal_acc']}})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'summary_table.csv', index=False)
    print('\n' + table.round(3).to_string(index=False))

    # 3. error analysis
    ea = pd.concat([error_analysis(d, r) for r in ['whole_v1', MAIN]])
    ea.to_csv(OUT / 'error_analysis.csv', index=False)
    print('\n' + ea.round(3).to_string(index=False))

    # 4. figures: ROC of the main models, score by subtype
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    ax = axes[0]
    for c, ls in [('clinical', '--'), ('center_v1', ':'), ('whole_v1', '-'), ('roi_box_max_v1', '-'),
                  (MAIN, '-'), (f'clin+{MAIN}', '-.')]:
        fpr, tpr, _ = roc_curve(y, d[c])
        ax.plot(fpr, tpr, ls=ls, lw=1.6, label=f'{labels[c]} ({roc_auc_score(y, d[c]):.3f})')
    ax.plot([0, 1], [0, 1], color='grey', lw=0.8, ls=':')
    ax.set(xlabel='1 - specificity', ylabel='sensitivity', title='Luminal vs non-Luminal, 749 patients (5-fold CV)')
    ax.legend(loc='lower right', fontsize=7)
    ax = axes[1]
    order = ['Luminal A', 'Luminal B', 'HER2-enriched', 'triple negative']
    data = [d.loc[d.subtype == s, f'{MAIN}_rank'] for s in order]
    ax.boxplot(data, showmeans=True)
    ax.set_xticks(range(1, 5), [f'{s}\n(n={len(x)})' for s, x in zip(order, data)], fontsize=8)
    ax.axhline(0.5, color='grey', lw=0.8, ls=':')
    ax.set(ylabel='image score (within-fold rank, higher = more Luminal)', title='Frozen-branch fusion score by subtype')
    fig.tight_layout()
    fig.savefig(OUT / 'roc_and_subtypes.png', dpi=200)
    d.to_csv(OUT / 'all_predictions.csv', index=False)
    print(f'\nsaved {OUT}')


if __name__ == '__main__':
    main()
