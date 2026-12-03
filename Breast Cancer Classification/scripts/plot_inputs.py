"""Slide figure: the four inputs compared, on one CMMD example (whole image, centre crop, heatmap ROI crop,
whole image + heatmap channel). Uses the precomputed heatmap channel (prepare_heatmap_channel.py) and ROI CSV.

Usage (from the 1projectfinal folder):  .venv\\Scripts\\python.exe scripts\\plot_inputs.py
"""
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from train_classifier import ROOT, content_box, square_crop

PNG = r'data\png_1520x912\D2-0651_L_CC.png'
GREEN, WHITE = (0.15, 0.75, 0.35), 'white'


def main():
    df = pd.read_csv(ROOT / 'data' / 'cmmd_subtype_images_png.csv')
    r = df[df.png == PNG].iloc[0]
    img = cv2.imdecode(np.fromfile(str(ROOT / PNG), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    hz = np.load(ROOT / 'data' / 'heatmap_channel_max_512x320.npz', allow_pickle=False)
    hm = hz['maps'][list(hz['png']).index(PNG)]
    b = pd.read_csv(ROOT / 'data' / 'rois' / 'roi_box_max.csv').set_index('png').loc[PNG]

    x0, y0, x1, y1 = content_box(r)
    ccx, ccy = (x0 + x1) / 2, (y0 + y1) / 2
    side = int(max(b.x_max - b.x_min, b.y_max - b.y_min) + 200)
    rcx, rcy = (b.x_min + b.x_max) / 2, (b.y_min + b.y_max) / 2
    small = cv2.resize(img, (320, 512), interpolation=cv2.INTER_AREA)

    plt.rcParams['font.family'] = 'Arial'
    fig, ax = plt.subplots(1, 4, figsize=(9, 3.3), dpi=250, gridspec_kw={'width_ratios': [0.62, 1, 1, 0.62]})
    ax[0].imshow(small, cmap='gray')
    ax[0].set_title('Whole image\n512 × 320', fontsize=10)
    ax[1].imshow(cv2.resize(square_crop(img, ccx, ccy, 448), (224, 224)), cmap='gray')
    ax[1].set_title('Centre crop (control)\n448 px → 224', fontsize=10)
    ax[2].imshow(cv2.resize(square_crop(img, rcx, rcy, side), (224, 224)), cmap='gray')
    ax[2].set_title('Heatmap ROI crop\nhard guidance', fontsize=10, color='#1c5cab')
    ax[3].imshow(small, cmap='gray')
    ax[3].imshow(np.ma.masked_less(hm, 8), cmap='jet', alpha=0.45, vmin=0, vmax=255)
    ax[3].set_title('Whole image + heatmap\nsoft guidance', fontsize=10, color='#1c5cab')
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_color('#c9c8c2')
    plt.rcParams['font.family'] = 'Arial'
    fig.tight_layout()
    out = ROOT / 'results' / 'final' / 'inputs.png'
    fig.savefig(out, facecolor='white')
    print('saved', out)


if __name__ == '__main__':
    main()
