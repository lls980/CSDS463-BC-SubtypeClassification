"""Preprocess CMMD DICOMs to 8-bit PNGs: crop to the breast, flip so the chest wall is on the left,
resize (keeping aspect ratio) into a 1520 x 912 canvas, pad the rest with zeros.

The canvas size matches the Mammo-CLIP-preprocessed VinDr images used by FPN-MIL (1520 x 912), so heatmaps from
FPN-MIL can be mapped back onto these PNGs. Every geometric step is logged in the output CSV so that coordinates on the
PNG can be converted back to the original DICOM:
    x_dicom = crop_x0 + (x_png / scale)  (then mirror horizontally if flipped)

Usage (from the 1projectfinal folder):
    .venv\\Scripts\\python.exe scripts\\preprocess_cmmd.py            # 1,498 subtype images
    .venv\\Scripts\\python.exe scripts\\preprocess_cmmd.py --all      # all 5,202 images
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom

ROOT = Path(__file__).resolve().parents[1]
OUT_H, OUT_W = 1520, 912


def imwrite_unicode(path, img):
    """cv2.imwrite fails silently on non-ASCII Windows paths (this project lives under a Chinese folder name)."""
    ok, buf = cv2.imencode(Path(path).suffix, img)
    if not ok:
        raise IOError(f'could not encode {path}')
    buf.tofile(str(path))


def imread_unicode(path, flags=cv2.IMREAD_GRAYSCALE):
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)
    if img is None:
        raise IOError(f'could not read {path}')
    return img


def breast_bbox(img):
    """Bounding box of the largest bright connected component (the breast)."""
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return 0, 0, img.shape[1], img.shape[0]
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = stats[i, :4]
    return int(x), int(y), int(w), int(h)


def process(args):
    row, out_dir = args
    img = pydicom.dcmread(ROOT / row['path']).pixel_array
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    h0, w0 = img.shape

    # Chest wall on the left: flip if the right half is brighter (more breast tissue)
    flipped = img[:, w0 // 2:].mean() > img[:, :w0 // 2].mean()
    if flipped:
        img = img[:, ::-1]

    x, y, w, h = breast_bbox(img)
    crop = np.ascontiguousarray(img[y:y + h, x:x + w])
    scale = min(OUT_H / h, OUT_W / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    canvas = np.zeros((OUT_H, OUT_W), np.uint8)
    canvas[:nh, :nw] = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)

    name = f"{row['patient_id']}_{row['side']}_{row['view']}.png"
    imwrite_unicode(out_dir / name, canvas)
    return {'path': row['path'], 'png': str((out_dir / name).relative_to(ROOT)), 'flipped': bool(flipped),
            'orig_h': h0, 'orig_w': w0, 'crop_x0': x, 'crop_y0': y, 'crop_w': w, 'crop_h': h,
            'scale': scale, 'content_h': nh, 'content_w': nw}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--all', action='store_true', help='process all 5,202 images instead of the subtype cohort')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()

    src = 'cmmd_images_all.csv' if a.all else 'cmmd_subtype_images.csv'
    df = pd.read_csv(ROOT / 'data' / src)
    out_dir = ROOT / 'data' / f'png_{OUT_H}x{OUT_W}'
    out_dir.mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(a.workers) as ex:
        meta = list(ex.map(process, [(r, out_dir) for r in df.to_dict('records')], chunksize=8))
    meta = pd.DataFrame(meta)
    missing = [p for p in meta.png if not (ROOT / p).is_file()]
    if missing:
        raise RuntimeError(f'{len(missing)} PNGs were not written, e.g. {missing[:3]}')
    df = df.merge(meta, on='path')
    out_csv = ROOT / 'data' / src.replace('.csv', '_png.csv')
    df.to_csv(out_csv, index=False)
    print(f'wrote {len(df)} PNGs to {out_dir}  |  table: {out_csv.name}')
    print('flipped:', int(df.flipped.sum()), ' by side:', df.groupby('side').flipped.mean().round(3).to_dict())
    print('crop size (median h x w):', int(df.crop_h.median()), 'x', int(df.crop_w.median()),
          ' scale median:', round(df.scale.median(), 3))


if __name__ == '__main__':
    main()
