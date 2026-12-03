"""Main result figure: 3-seed ensemble AUC with 95% CI (filled dot) and the three single runs (open dots).

Reads results/robustness/ensembles.csv and per_seed.csv (written by seed_analysis.py) and the clinical baseline.
Output: results/final/main_results.png
Usage (from the 1projectfinal folder):  .venv\\Scripts\\python.exe scripts\\plot_main_results.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from compare_runs import ROOT
from seed_analysis import auc_ci

R = ROOT / 'results' / 'robustness'
BLUE, GREY, INK, INK2 = '#2a78d6', '#8a8984', '#0b0b0b', '#52514e'

# label, ensemble name, per-seed model name, heatmap-guided?
ROWS = [('Clinical: age + lesion type', None, None, False),
        ('Centre crop (control)', 'ensemble3 center', 'center', False),
        ('Heatmap ROI crop (hard guidance)', 'ensemble3 roi_box', 'roi_box', True),
        ('Whole image', 'ensemble3 whole', 'whole', False),
        ('Whole image + ROI fusion', 'ensemble3 frozen_fusion', 'frozen_fusion', True),
        ('Whole image + heatmap channel\n(soft guidance, exploratory)', 'ensemble3 whole_hm', 'whole_hm', True)]


def main():
    ens = pd.read_csv(R / 'ensembles.csv').set_index('model')
    seeds = pd.read_csv(R / 'per_seed.csv')
    seeds = seeds[seeds.seed.isin([42, 43, 44])].drop_duplicates(['model', 'seed'])
    clin = pd.read_csv(ROOT / 'results' / 'clinical_baseline' / 'oof_predictions.csv')
    c_auc, c_lo, c_hi = auc_ci(clin.luminal.values, clin.prob_age_and_lesion_type.values)

    plt.rcParams['font.family'] = 'Arial'
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=300)
    for i, (label, ek, sk, hm) in enumerate(ROWS[::-1]):
        col = BLUE if hm else GREY
        if ek is None:
            auc, lo, hi = c_auc, c_lo, c_hi
        else:
            auc, lo, hi = ens.loc[ek, ['auc', 'lo', 'hi']]
            s = seeds[seeds.model == sk].pooled_auc.values
            ax.scatter(s, [i] * len(s), s=22, facecolors='white', edgecolors=col, linewidths=1.2, zorder=3)
        ax.plot([lo, hi], [i, i], color=col, lw=2, solid_capstyle='round', zorder=2)
        ax.scatter([auc], [i], s=60, color=col, edgecolors='white', linewidths=1.5, zorder=4)
        ax.text(0.725, i, f'{auc:.3f}', va='center', ha='left', color=INK, fontsize=9,
                fontweight='bold' if 'channel' in label else 'normal')
    ax.axvline(0.5, color=INK2, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.text(0.502, len(ROWS) - 0.45, 'chance', color=INK2, fontsize=7.5, va='bottom')
    ax.set_yticks(range(len(ROWS)), [r[0] for r in ROWS[::-1]], fontsize=8.5, color=INK)
    ax.set_xlim(0.47, 0.75)
    ax.set_ylim(-0.6, len(ROWS) - 0.3)
    ax.set_xlabel('Patient-level AUC (Luminal vs non-Luminal, 749 patients)', fontsize=8.5, color=INK2)
    ax.tick_params(axis='x', labelsize=8, colors=INK2)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color='#e6e5e0', lw=0.8, zorder=0)
    for s in ['top', 'right', 'left']:
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color('#c9c8c2')
    h = [plt.Line2D([], [], marker='o', ls='-', color=BLUE, mec='white', label='uses the FPN-MIL heatmap'),
         plt.Line2D([], [], marker='o', ls='-', color=GREY, mec='white', label='no heatmap'),
         plt.Line2D([], [], marker='o', ls='', mfc='white', mec=GREY, label='single training run (3 seeds)')]
    ax.legend(handles=h, loc='lower center', bbox_to_anchor=(0.35, 1.0), ncol=3, frameon=False, fontsize=7.5,
              handlelength=1.6, columnspacing=1.2)
    fig.tight_layout()
    out = ROOT / 'results' / 'final' / 'main_results.png'
    fig.savefig(out, facecolor='white')
    print('saved', out)


if __name__ == '__main__':
    main()
