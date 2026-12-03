"""Figure: heatmap (max of mass/calc) + ROI box + 448 px peak crop, next to the centre-crop control.

Usage (from the 1projectfinal folder):
    .venv\\Scripts\\python.exe scripts\\plot_rois.py --n 8 --out results\\heatmap_check\\roi_boxes.png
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--seed', type=int, default=3)
    ap.add_argument('--map', default='max')
    ap.add_argument('--crop', type=int, default=448)
    ap.add_argument('--out', default='results/heatmap_check/roi_boxes.png')
    a = ap.parse_args()

    df = pd.read_csv(ROOT / 'data' / 'cmmd_subtype_images_png.csv')
    rois = pd.read_csv(ROOT / 'data' / 'rois' / 'heatmap_rois.csv')
    rois = rois[rois['map'] == a.map].set_index('png')
    sample = df.sample(a.n, random_state=a.seed)
    fig, axes = plt.subplots(1, a.n, figsize=(2.6 * a.n, 4.8))
    for ax, r in zip(np.atleast_1d(axes), sample.itertuples()):
        img = imread_gray(ROOT / r.png)
        stem = Path(r.png).stem
        hm = np.maximum(*[np.load(HM_DIR / f'{stem}_{k}.npy', allow_pickle=False)[:H, :W] for k in ('mass', 'calc')])
        b = rois.loc[r.png]
        ax.imshow(img, cmap='gray')
        ax.imshow(np.ma.masked_where(hm <= 0, hm), cmap='jet', alpha=0.35, vmin=0, vmax=1)
        ax.add_patch(Rectangle((b.x_min, b.y_min), b.box_w, b.box_h, fill=False, ec='lime', lw=1.5))
        h = a.crop / 2
        ax.add_patch(Rectangle((b.peak_x - h, b.peak_y - h), a.crop, a.crop, fill=False, ec='yellow', lw=1, ls='--'))
        cx, cy = r.content_w / 2, r.content_h / 2
        ax.add_patch(Rectangle((cx - h, cy - h), a.crop, a.crop, fill=False, ec='white', lw=1, ls=':'))
        ax.set_title(f'{stem}\n{r.subtype}, {r.abnormality}', fontsize=8)
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.axis('off')
    fig.suptitle('green: heatmap ROI box   yellow: 448 px crop at heatmap peak   white: centre-crop control', fontsize=10)
    fig.tight_layout()
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print('saved', out)


if __name__ == '__main__':
    main()
