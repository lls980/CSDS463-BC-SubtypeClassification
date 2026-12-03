"""Qualitative figure: confident correct and confident wrong patients of the final model, with the FPN-MIL heatmap
(max of mass / calc), the square ROI crop the ROI branch sees (box + 100 px margin), and that crop enlarged.

Run scripts/final_analysis.py first (it writes results/final/all_predictions.csv).

Usage (from the 1projectfinal folder):
    .venv\\Scripts\\python.exe scripts\\plot_cases.py
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from heatmap_to_roi import HM_DIR, H, W, imread_gray, ROOT  # noqa: E402
from train_classifier import square_crop  # noqa: E402


def pick(d, col, n_correct=2, n_wrong=1):
    lum, non = d[d.luminal == 1].sort_values(col), d[d.luminal == 0].sort_values(col)
    return pd.concat([
        lum.tail(n_correct).assign(case='correct: Luminal'),
        non.head(n_correct).assign(case='correct: non-Luminal'),
        non.tail(n_wrong).assign(case='wrong: called Luminal'),
        lum.head(n_wrong).assign(case='wrong: called non-Luminal'),
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='fusion_frozen_v1')
    ap.add_argument('--margin', type=int, default=100)
    ap.add_argument('--out', default='results/final/example_cases.png')
    a = ap.parse_args()

    d = pd.read_csv(ROOT / 'results' / 'final' / 'all_predictions.csv')
    imgs = pd.read_csv(ROOT / 'data' / 'cmmd_subtype_images_png.csv')
    rois = pd.read_csv(ROOT / 'data' / 'rois' / 'heatmap_rois.csv')
    rois = rois[rois['map'] == 'max'].set_index('png')
    cases = pick(d, f'{a.run}_rank')

    fig, axes = plt.subplots(2, len(cases), figsize=(2.5 * len(cases), 7.2),
                             gridspec_kw={'height_ratios': [1.65, 1]})
    for j, r in enumerate(cases.itertuples()):
        views = imgs[imgs.patient_id == r.patient_id].sort_values('view')  # CC before MLO
        png = views.png.iloc[0]
        img = imread_gray(ROOT / png)
        hm = np.maximum(*[np.load(HM_DIR / f'{Path(png).stem}_{k}.npy', allow_pickle=False)[:H, :W]
                          for k in ('mass', 'calc')])
        b = rois.loc[png]
        side = int(max(b.x_max - b.x_min, b.y_max - b.y_min) + 2 * a.margin)
        cx, cy = (b.x_min + b.x_max) / 2, (b.y_min + b.y_max) / 2
        ax = axes[0, j]
        ax.imshow(img, cmap='gray')
        ax.imshow(np.ma.masked_where(hm <= 0, hm), cmap='jet', alpha=0.35, vmin=0, vmax=1)
        ax.add_patch(Rectangle((cx - side / 2, cy - side / 2), side, side, fill=False, ec='lime', lw=1.5))
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.set_title(f'{r.case}\n{r.patient_id} {views.view.iloc[0]}\n{r.subtype}, {r.abnormality}, age {r.age}\n'
                     f'score {getattr(r, a.run + "_rank"):.2f}', fontsize=7.5)
        ax.axis('off')
        ax = axes[1, j]
        ax.imshow(square_crop(img, cx, cy, side), cmap='gray')
        ax.axis('off')
    fig.suptitle('Final model (whole + heatmap ROI). Score = within-fold rank, high = Luminal. Colour: FPN-MIL heatmap '
                 '(max of mass/calc); green: ROI crop; bottom row: ROI branch input', fontsize=9)
    fig.tight_layout()
    out = ROOT / a.out
    fig.savefig(out, dpi=150)
    print('saved', out)


if __name__ == '__main__':
    main()
