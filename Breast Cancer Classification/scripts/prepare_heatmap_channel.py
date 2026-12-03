"""Shrink the FPN-MIL heatmaps to the whole-image input size, for train_classifier.py --mode whole_hm.

For every image in data/cmmd_subtype_images_png.csv: heatmap[:1520, :912] (lines up with the PNG, see heatmap_to_roi.py),
map = mass, calc or their pixel-wise max, set to 0 outside the breast (PNG > 10), resized to H x W with INTER_AREA
(the same resize as the whole image), stored as uint8 (x 255).

Output: data/heatmap_channel_<map>_<H>x<W>.npz with 'png' (paths, same order as the CSV) and 'maps' (N x H x W uint8).

Usage (from the 1projectfinal folder; -I because the heatmaps are downloaded files):
    .venv\\Scripts\\python.exe -I scripts\\prepare_heatmap_channel.py
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HM_DIR = ROOT / 'aggregated_heatmaps' / 'aggregated_heatmaps'
H, W = 1520, 912


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', choices=['max', 'mass', 'calc'], default='max')
    ap.add_argument('--size', type=int, nargs=2, default=[512, 320], help='H W (same as --whole-size)')
    a = ap.parse_args()

    df = pd.read_csv(ROOT / 'data' / 'cmmd_subtype_images_png.csv')
    h, w = a.size
    out = np.zeros((len(df), h, w), np.uint8)
    for n, png in enumerate(df.png):
        stem = Path(png).stem
        img = cv2.imdecode(np.fromfile(str(ROOT / png), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        maps = [np.load(HM_DIR / f'{stem}_{k}.npy', allow_pickle=False)[:H, :W].astype(np.float32)
                for k in (('mass', 'calc') if a.map == 'max' else (a.map,))]
        hm = np.clip(np.maximum.reduce(maps), 0, 1) * (img > 10)
        out[n] = np.round(cv2.resize(hm, (w, h), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)
        if n % 300 == 0:
            print(n, flush=True)
    path = ROOT / 'data' / f'heatmap_channel_{a.map}_{h}x{w}.npz'
    np.savez_compressed(path, png=np.array(df.png.tolist(), dtype='U'), maps=out)
    print(f'saved {path}  mean {out.mean():.1f}  nonzero {(out > 0).mean():.3f}')


if __name__ == '__main__':
    main()
