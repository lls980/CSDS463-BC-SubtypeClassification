"""Turn FPN-MIL attention heatmaps (from Lauren) into ROI boxes on the 1520 x 912 PNGs.

Heatmaps: aggregated_heatmaps/aggregated_heatmaps/<png stem>_{mass,calc}.npy, float32 1536 x 1024, min-max normalised.
They are the PNG zero-padded at the bottom/right to 1536 x 1024 (checked by overlaying), so heatmap[:1520, :912]
lines up with the PNG pixel by pixel.

For each image and each map (mass, calc, and max = pixel-wise max of the two):
  1. keep only the breast, eroded by --edge px, so peaks on the skin line / image border are ignored;
  2. smooth with a Gaussian (sigma --sigma px) and take the peak;
  3. threshold at --rel-thr x peak, take the connected component that contains the peak, and use its bounding box,
     capped at --max-box px per side around the peak.

Outputs (data/rois/):
  heatmap_rois.csv            all values (peak, box, box area) for every image and map
  roi_peak_<map>.csv          box = the peak point; train with --roi-size fixed (crop of --crop-size around the peak)
  roi_box_<map>.csv           box = thresholded component; train with --roi-size box (box + --margin, Luo et al.)

Usage (from the 1projectfinal folder):
    .venv\\Scripts\\python.exe scripts\\heatmap_to_roi.py
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HM_DIR = ROOT / 'aggregated_heatmaps' / 'aggregated_heatmaps'
H, W = 1520, 912


def imread_gray(path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)


def roi_from_map(hm, valid, a):
    s = cv2.GaussianBlur(hm, (0, 0), a.sigma) * valid
    py, px = np.unravel_index(np.argmax(s), s.shape)
    peak = float(s[py, px])
    mask = (s >= a.rel_thr * peak).astype(np.uint8)
    _, lab = cv2.connectedComponents(mask)
    ys, xs = np.nonzero(lab == lab[py, px])
    half = a.max_box // 2
    x0, x1 = max(xs.min(), px - half), min(xs.max(), px + half)
    y0, y1 = max(ys.min(), py - half), min(ys.max(), py + half)
    return {'peak_x': int(px), 'peak_y': int(py), 'peak': peak,
            'x_min': int(x0), 'y_min': int(y0), 'x_max': int(x1), 'y_max': int(y1),
            'box_w': int(x1 - x0 + 1), 'box_h': int(y1 - y0 + 1)}


def process(job):
    png, a = job
    stem = Path(png).stem
    img = imread_gray(ROOT / png)
    breast = (img > 10).astype(np.uint8)
    # image borders count as background, so peaks on the top/bottom edge of the field of view are also removed
    valid = cv2.erode(breast, np.ones((2 * a.edge + 1, 2 * a.edge + 1), np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32)
    maps = {k: np.load(HM_DIR / f'{stem}_{k}.npy', allow_pickle=False)[:H, :W].astype(np.float32)
            for k in ('mass', 'calc')}
    maps['max'] = np.maximum(maps['mass'], maps['calc'])
    out = []
    for k, hm in maps.items():
        out.append({'png': png, 'map': k, **roi_from_map(hm, valid, a)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--edge', type=int, default=25, help='px removed from the breast border before peak search')
    ap.add_argument('--sigma', type=float, default=12, help='Gaussian smoothing (px) before peak search')
    ap.add_argument('--rel-thr', type=float, default=0.5, help='component threshold relative to the peak')
    ap.add_argument('--max-box', type=int, default=448, help='max box side (px) around the peak')
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()

    df = pd.read_csv(ROOT / 'data' / 'cmmd_subtype_images_png.csv')
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for res in ex.map(process, [(p, a) for p in df.png], chunksize=8) for r in res]
    t = pd.DataFrame(rows)
    out = ROOT / 'data' / 'rois'
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / 'heatmap_rois.csv', index=False)
    for k, g in t.groupby('map'):
        g[['png', 'x_min', 'y_min', 'x_max', 'y_max']].to_csv(out / f'roi_box_{k}.csv', index=False)
        g.assign(x_min=g.peak_x, x_max=g.peak_x, y_min=g.peak_y, y_max=g.peak_y)[
            ['png', 'x_min', 'y_min', 'x_max', 'y_max']].to_csv(out / f'roi_peak_{k}.csv', index=False)
    print(f'{len(df)} images -> {out}')
    print(t.groupby('map')[['box_w', 'box_h', 'peak']].describe().round(1).T.to_string())
    piv = t.pivot(index='png', columns='map', values=['peak_x', 'peak_y'])
    d = np.hypot(piv['peak_x']['mass'] - piv['peak_x']['calc'], piv['peak_y']['mass'] - piv['peak_y']['calc'])
    print('\nmass vs calc peak distance (px): median', round(float(d.median()), 1),
          ' share within 100 px:', round(float((d < 100).mean()), 3))


if __name__ == '__main__':
    main()
