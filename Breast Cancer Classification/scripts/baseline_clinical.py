"""Non-imaging baseline: logistic regression on age + lesion type (mass / calcification / both).

Tells us how much of the Luminal vs non-Luminal signal is already explained without looking at the image.
Uses the same patient-level folds as the image models (out-of-fold predictions, pooled over 5 folds).

Usage (from the 1projectfinal folder):
    .venv\\Scripts\\python.exe scripts\\baseline_clinical.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline

from eval_utils import summarize, fmt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'clinical_baseline'


def oof_predictions(pats, features):
    num = [f for f in features if f == 'age']
    cat = [f for f in features if f != 'age']
    pre = ColumnTransformer([('num', StandardScaler(), num),
                             ('cat', OneHotEncoder(handle_unknown='ignore'), cat)])
    model = make_pipeline(pre, LogisticRegression(class_weight='balanced', max_iter=1000))
    prob = np.zeros(len(pats))
    for k in sorted(pats.fold.unique()):
        tr, te = pats.fold != k, pats.fold == k
        model.fit(pats.loc[tr, features], pats.loc[tr, 'luminal'])
        prob[te.values] = model.predict_proba(pats.loc[te, features])[:, 1]
    return prob


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pats = pd.read_csv(ROOT / 'data' / 'cmmd_subtype_patients.csv')
    print(f'{len(pats)} patients, {pats.luminal.mean():.1%} Luminal\n')

    rows = []
    for name, feats in [('age', ['age']),
                        ('lesion type', ['abnormality']),
                        ('age + lesion type', ['age', 'abnormality'])]:
        prob = oof_predictions(pats, feats)
        m = summarize(pats.luminal, prob)
        rows.append({'features': name, **m})
        pats[f'prob_{name.replace(" ", "_").replace("+", "and")}'] = prob
        print(f'{name:<18} {fmt(m)}')

    pd.DataFrame(rows).to_csv(OUT / 'metrics.csv', index=False)
    pats.to_csv(OUT / 'oof_predictions.csv', index=False)
    print('\nLuminal rate by lesion type:')
    print(pats.groupby('abnormality').luminal.agg(['mean', 'count']).round(3))


if __name__ == '__main__':
    main()
