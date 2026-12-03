"""Figure 1 of the report: the pipeline, drawn on one real CMMD example.

Usage (from the 1projectfinal folder):
    .venv\\Scripts\\python.exe scripts\\plot_pipeline.py --png data\\png_1520x912\\D2-0651_L_CC.png
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

from heatmap_to_roi import HM_DIR, H, W, imread_gray, ROOT  # noqa: E402
from train_classifier import square_crop  # noqa: E402


def box(fig, x, y, w, h, text, fc='#eef3fb', ec='#4a6fa5', fs=8, bold=False):
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.004,rounding_size=0.012',
                                  transform=fig.transFigure, fc=fc, ec=ec, lw=1))
    fig.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
             fontweight='bold' if bold else 'normal', wrap=True)


def arrow(fig, p, q):
    fig.add_artist(FancyArrowPatch(p, q, transform=fig.transFigure, arrowstyle='-|>', mutation_scale=10,
                                   lw=1, color='#333333'))


def thumb(fig, rect, img, title, cmap='gray', overlay=None, rects=()):
    ax = fig.add_axes(rect)
    ax.imshow(img, cmap=cmap)
    if overlay is not None:
        ax.imshow(np.ma.masked_where(overlay <= 0, overlay), cmap='jet', alpha=0.4, vmin=0, vmax=1)
    for r in rects:
        ax.add_patch(r)
    ax.set_title(title, fontsize=7.5)
    ax.axis('off')
    return ax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--png', default=r'data\png_1520x912\D2-0651_L_CC.png')
    ap.add_argument('--out', default='results/final/pipeline.png')
    a = ap.parse_args()

    png = a.png.replace('/', '\\')
    img = imread_gray(ROOT / png)
    stem = Path(png).stem
    maps = {k: np.load(HM_DIR / f'{stem}_{k}.npy', allow_pickle=False)[:H, :W] for k in ('mass', 'calc')}
    hm = np.maximum(maps['mass'], maps['calc'])
    rois = pd.read_csv(ROOT / 'data' / 'rois' / 'heatmap_rois.csv')
    b = rois[(rois['map'] == 'max') & (rois.png == png)].iloc[0]
    side = int(max(b.x_max - b.x_min, b.y_max - b.y_min) + 200)
    cx, cy = (b.x_min + b.x_max) / 2, (b.y_min + b.y_max) / 2
    crop = cv2.resize(square_crop(img, cx, cy, side), (224, 224), interpolation=cv2.INTER_AREA)
    whole = cv2.resize(img, (320, 512), interpolation=cv2.INTER_AREA)

    fig = plt.figure(figsize=(10, 4.3))
    # column 1: input
    thumb(fig, [0.005, 0.30, 0.11, 0.55], img, 'CMMD mammogram\n(1520 x 912, CC/MLO)')
    # column 2: FPN-MIL
    box(fig, 0.135, 0.62, 0.13, 0.2, 'FPN-MIL (mass)\n+ FPN-MIL (calc)\ntrained on VinDr-Mammo\nweights frozen', fs=7.5)
    arrow(fig, (0.117, 0.62), (0.135, 0.70))
    # column 3: heatmap + ROI
    thumb(fig, [0.285, 0.46, 0.10, 0.45], img, 'attention heatmap\nmax(mass, calc)', overlay=hm,
          rects=[Rectangle((cx - side / 2, cy - side / 2), side, side, fill=False, ec='lime', lw=1.3)])
    arrow(fig, (0.265, 0.72), (0.29, 0.70))
    box(fig, 0.39, 0.60, 0.135, 0.25, 'heatmap -> ROI\n1. breast mask (eroded)\n2. smooth, find peak\n'
        '3. region > 0.5 x peak\n4. box + 100 px margin', fs=7)
    arrow(fig, (0.383, 0.70), (0.39, 0.70))
    thumb(fig, [0.535, 0.59, 0.095, 0.26], crop, 'ROI crop 224 x 224')
    arrow(fig, (0.52, 0.72), (0.54, 0.72))
    # whole-image path
    thumb(fig, [0.535, 0.08, 0.095, 0.36], whole, 'whole image 512 x 320')
    arrow(fig, (0.117, 0.40), (0.54, 0.30))
    # branches
    box(fig, 0.655, 0.62, 0.12, 0.18, 'ROI branch\nDenseNet121-CBAM', fc='#fdf1e6', ec='#c0702a')
    box(fig, 0.655, 0.17, 0.12, 0.18, 'whole-image branch\nDenseNet121-CBAM', fc='#fdf1e6', ec='#c0702a')
    arrow(fig, (0.632, 0.72), (0.655, 0.71))
    arrow(fig, (0.632, 0.26), (0.655, 0.26))
    box(fig, 0.80, 0.40, 0.09, 0.2, 'fusion head\n[1024 | 1024]\n-> linear', fc='#e9f5ea', ec='#3c8d40')
    arrow(fig, (0.775, 0.70), (0.80, 0.55))
    arrow(fig, (0.775, 0.27), (0.80, 0.45))
    box(fig, 0.905, 0.40, 0.09, 0.2, 'P(Luminal)\n(+ age, lesion\ntype: logistic\nregression)', fc='#f4f4f4',
        ec='#666666', fs=7.5)
    arrow(fig, (0.89, 0.50), (0.905, 0.50))
    fig.text(0.16, 0.22, 'Controls (same crop size, no heatmap):\ncentre crop, random crop (448 px);\n'
             'whole image alone; clinical only', fontsize=7.5, va='top', style='italic')
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220)
    print('saved', out)


if __name__ == '__main__':
    main()
