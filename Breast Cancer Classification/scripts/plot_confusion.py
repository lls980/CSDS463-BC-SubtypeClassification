"""Slide figure: confusion matrices of the baseline (whole image) and the soft-guidance model (whole + heatmap
channel). Each patient's probability is the mean over the three training seeds; threshold 0.5 (not tuned).

Usage (from the 1projectfinal folder):  .venv\\Scripts\\python.exe scripts\\plot_confusion.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = {'Baseline: whole image': ['whole_v1', 'whole_s43', 'whole_s44'],
        'Whole image + heatmap channel': ['whole_hm_v1', 'whole_hm_s43', 'whole_hm_s44']}
CMAPS = {'Baseline: whole image': 'Greys', 'Whole image + heatmap channel': 'Blues'}


def mean_prob(runs):
    dfs = [pd.read_csv(ROOT / 'results' / r / 'test_predictions_patient.csv').set_index('patient_id') for r in runs]
    out = dfs[0][['luminal']].copy()
    out['prob'] = np.mean([d.loc[out.index, 'prob'] for d in dfs], axis=0)
    return out


def main():
    plt.rcParams['font.family'] = 'Arial'
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), dpi=250)
    for ax, (name, runs) in zip(axes, RUNS.items()):
        d = mean_prob(runs)
        y, p = d.luminal.values, (d.prob.values >= 0.5).astype(int)
        # rows = true class, cols = predicted class; order Luminal, non-Luminal
        cm = np.array([[np.sum((y == 1) & (p == 1)), np.sum((y == 1) & (p == 0))],
                       [np.sum((y == 0) & (p == 1)), np.sum((y == 0) & (p == 0))]])
        sens, spec = cm[0, 0] / cm[0].sum(), cm[1, 1] / cm[1].sum()
        acc = (cm[0, 0] + cm[1, 1]) / cm.sum()
        rate = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(rate, cmap=CMAPS[name], vmin=0, vmax=1.2)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{cm[i, j]}\n({rate[i, j]:.0%})', ha='center', va='center', fontsize=12,
                        color='white' if rate[i, j] > 0.6 else 'black')
        ax.set_xticks([0, 1], ['Luminal', 'non-Luminal'])
        ax.set_yticks([0, 1], ['Luminal\n(n = %d)' % cm[0].sum(), 'non-Luminal\n(n = %d)' % cm[1].sum()])
        ax.set_xlabel('Predicted', fontsize=10)
        ax.set_ylabel('True', fontsize=10)
        ax.set_title(f'{name}\nsensitivity {sens:.2f}   specificity {spec:.2f}', fontsize=10.5,
                     color='#1c5cab' if 'heatmap' in name else 'black')
        for s in ax.spines.values():
            s.set_color('#c9c8c2')
        print(name, cm.tolist(), f'sens {sens:.3f} spec {spec:.3f} acc {acc:.3f}')
    fig.tight_layout()
    out = ROOT / 'results' / 'final' / 'confusion.png'
    fig.savefig(out, facecolor='white')
    print('saved', out)


if __name__ == '__main__':
    main()
