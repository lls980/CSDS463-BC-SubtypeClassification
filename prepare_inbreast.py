"""Convert annotated INbreast mass or calcification images to the FPN-MIL input layout.
Written for this experiment; not an official author script.
"""
import argparse
import ast
import csv
import hashlib
import json
import plistlib
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT = 912, 1520
LESION_LABELS = {'mass': 'Mass', 'calcification': 'Suspicious_Calcification'}
FINDING_CATEGORIES = {'mass': 'Mass', 'calcification': 'Suspicious Calcification'}
EDGE_TOL = 2  # px
COORDS = ['resized_xmin', 'resized_ymin', 'resized_xmax', 'resized_ymax']


def lesion_boxes(xml, lesion='mass', calcification_mode='cluster'):
    """One box per selected ROI, using original pixel coordinates.

    Cluster mode uses only explicitly annotated Cluster ROIs; no clustering
    is inferred from individual points. Individual mode uses only Calcification
    ROIs and assigns a one-pixel extent on degenerate axes (a point proxy).
    """
    if lesion not in LESION_LABELS or calcification_mode not in {'cluster', 'individual'}:
        raise ValueError('Unknown lesion or calcification mode')
    if lesion == 'mass' and calcification_mode != 'cluster':
        raise ValueError('Individual mode applies only to calcifications')
    wanted = 'mass' if lesion == 'mass' else (
        'cluster' if calcification_mode == 'cluster' else 'calcification')
    with xml.open('rb') as f:
        document = plistlib.load(f)
    images = document['Images']
    if len(images) != 1:
        raise ValueError(f'Expected one image in {xml.name}')
    boxes = []
    for roi in images[0]['ROIs']:
        if str(roi['Name']).strip().casefold() != wanted:
            continue
        points = np.asarray([ast.literal_eval(p) if isinstance(p, str) else p
                             for p in roi['Point_px']], dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError(f'Invalid {wanted} contour')
        low, high = points.min(axis=0), points.max(axis=0)
        if wanted == 'calcification':
            # Point/line annotations have no measured width/height. A one-pixel
            # proxy is explicit, not an estimated clinical lesion size.
            degenerate = high == low
            low[degenerate] -= 0.5
            high[degenerate] += 0.5
        if np.any(high <= low):
            raise ValueError(f'Degenerate {wanted} contour')
        boxes.append([*low.tolist(), *high.tolist()])
    return boxes


def mass_boxes(xml):
    return lesion_boxes(xml, 'mass')


def longest_indices(mask):
    # Match the run-selection convention of Mammo-CLIP's VinDr converter.
    n = len(mask)
    left = np.maximum.accumulate(np.where(mask, 0, np.arange(n)))
    right = n - 1 - np.maximum.accumulate(np.where(mask[::-1], 0, np.arange(n)))[::-1]
    run = right - left - 1
    idx = np.flatnonzero(run == run.max())
    if not len(idx) or not mask.any() or len(idx) < 2 or np.any(np.diff(idx) != 1):
        raise ValueError('Ambiguous breast crop; inspect original image')
    return idx


def preprocess(pixels, photometric, boxes):
    """Adapt Mammo-CLIP's VinDr border/inversion/min-max/crop/resize pipeline.
    Return resized PNG pixels, boxes, and original-image crop bounds.
    """
    if pixels.ndim != 2 or min(pixels.shape) <= 10:
        raise ValueError('Expected a single grayscale mammogram')
    a = pixels[5:-5, 5:-5].astype(np.float32)
    if photometric == 'MONOCHROME1':
        a = a.max() - a
    elif photometric != 'MONOCHROME2':
        raise ValueError(f'Unsupported photometric interpretation: {photometric}')
    a -= a.min()
    if a.max() <= 0:
        raise ValueError('Constant image')
    a = (a / a.max() * 255).astype(np.uint8)
    foreground = np.where(a > 40, a, 0)
    h = foreground.shape[0]
    cols = longest_indices(foreground[h//2-int(h*.4):h//2+int(h*.4)].std(axis=0) != 0)
    foreground = foreground[:, cols]
    w = foreground.shape[1]
    rows = longest_indices(foreground[:, w//2-int(w*.4):w//2+int(w*.4)].std(axis=1) != 0)
    # The 5-pixel removed border must also be included in the offsets.
    x0, y0 = int(cols[0])+5, int(rows[0])+5
    x1, y1 = int(cols[-1])+6, int(rows[-1])+6
    crop = a[np.ix_(rows, cols)]
    H, W = pixels.shape
    scaled, clipped = [], 0
    for xmin, ymin, xmax, ymax in boxes:
        # A lesion may overshoot the crop only on a side where the crop already
        # reaches the 5-pixel border removed above (those pixels no longer exist).
        # It is then clipped to the crop and reported; any other overshoot fails.
        ok = ((xmin >= x0-EDGE_TOL or x0 <= 6) and (ymin >= y0-EDGE_TOL or y0 <= 6)
            and (xmax < x1+EDGE_TOL or x1 >= W-6) and (ymax < y1+EDGE_TOL or y1 >= H-6))
        if not ok:
            raise ValueError(f'Lesion box outside crop: {[xmin,ymin,xmax,ymax]} vs {[x0,y0,x1,y1]}')
        box = [max(xmin, x0), max(ymin, y0), min(xmax, x1-1), min(ymax, y1-1)]
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(f'Lesion lies inside the removed border: {[xmin,ymin,xmax,ymax]}')
        clipped += box != [xmin, ymin, xmax, ymax]
        xmin, ymin, xmax, ymax = box
        sx, sy = WIDTH/(x1-x0), HEIGHT/(y1-y0)
        scaled.append([(xmin-x0)*sx, (ymin-y0)*sy, (xmax-x0)*sx, (ymax-y0)*sy])
    png = cv2.resize(crop, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    return png, scaled, [x0,y0,x1,y1], clipped


def write_csv(path, rows, columns):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def grouped_row(patient, image, boxes, lesion='mass'):
    # The authors' loader expects JSON strings containing Python list literals,
    # plus four serialized coordinate lists, one entry per finding.
    label = LESION_LABELS[lesion]
    row = {'patient_id': patient, 'image_id': image, 'split': 'test', label: 1,
    #       'finding_categories': json.dumps([str([label]) for _ in boxes])}
            'finding_categories': json.dumps([str([FINDING_CATEGORIES[lesion]]) for _ in boxes])}
    for j, name in enumerate(COORDS):
        row[name] = str([round(float(b[j]), 6) for b in boxes])
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True, help='Folder containing AllDICOMs and AllXML')
    p.add_argument('--out', type=Path, required=True, help='New output folder')
    p.add_argument('--lesion', choices=LESION_LABELS, default='mass')
    p.add_argument('--calcification-mode', choices=['cluster','individual'], default='cluster',
                   help='Cluster ROIs only (default), or individual Calcification ROIs only')
    p.add_argument('--limit', type=int, default=0, help='0 = all selected-lesion-positive images; 5 = smoke test')
    opt = p.parse_args()
    if opt.limit < 0:
        p.error('--limit must be >= 0')
    if opt.lesion == 'mass' and opt.calcification_mode != 'cluster':
        p.error('--calcification-mode individual requires --lesion calcification')
    label = LESION_LABELS[opt.lesion]
    annotation_mode = 'mass' if opt.lesion == 'mass' else opt.calcification_mode
    import pydicom
    dicom_dir, xml_dir = opt.source/'AllDICOMs', opt.source/'AllXML'
    if not dicom_dir.is_dir() or not xml_dir.is_dir():
        p.error('Source must contain AllDICOMs and AllXML')
    if opt.out.exists():
        p.error('Choose a new output folder to avoid mixing old and new results')
    opt.out.mkdir(parents=True)
    (opt.out/'previews').mkdir()
    rows, audit = [], []
    seen = set()
    files = sorted(f for f in dicom_dir.iterdir() if f.suffix.lower() in {'.dcm','.dicom'})
    if not files:
        p.error('No .dcm or .dicom files found')
    for path in files:
        image_id = path.stem.split('_')[0]
        record = dict(image_id=image_id, dicom=path.name, status='', detail='', crop='', lesion_count=0, lesion=opt.lesion, annotation_mode=annotation_mode)
        audit.append(record)
        xml = xml_dir/(image_id+'.xml')
        try:
            if image_id in seen:
                raise ValueError('Duplicate image ID')
            seen.add(image_id)
            if not xml.is_file():
                record['status'] = 'missing_xml'; continue
            boxes = lesion_boxes(xml, opt.lesion, opt.calcification_mode)
            record['lesion_count'] = len(boxes)
            if not boxes:
                record['status'] = 'no_selected_roi'; continue
            ds = pydicom.dcmread(path)
            patient_id = str(getattr(ds, 'PatientID', '')).strip()
            patient = 'p_'+hashlib.sha256((patient_id or image_id).encode()).hexdigest()[:16]
            png, scaled, crop, clipped = preprocess(ds.pixel_array, str(ds.PhotometricInterpretation), boxes)
            filename = image_id+'.png'
            destination = opt.out/'images_png'/patient/filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(destination), png):
                raise OSError('Failed to save PNG')
            # Draw boxes on a separate review image, never on model input.
            preview = cv2.cvtColor(png, cv2.COLOR_GRAY2BGR)
            for x0,y0,x1,y1 in scaled:
                cv2.rectangle(preview, (round(x0),round(y0)), (round(x1),round(y1)), (0,255,0), 3)
            if not cv2.imwrite(str(opt.out/'previews'/filename), preview):
                raise OSError('Failed to save preview')
            rows.append(grouped_row(patient, filename, scaled, opt.lesion))
            record['status'], record['crop'] = 'ok', json.dumps(crop)
            if clipped:
                record['detail'] = f'{clipped} box(es) clipped at removed 5-px image border'
                print(f'NOTE {filename}: {clipped} box(es) clipped at image border')
            print(f'{filename}: {len(scaled)} {annotation_mode} ROI(s)')
        except Exception as exc:
            record['status'], record['detail'] = 'error', str(exc)
            print(f'ERROR {path.name}: {exc}')
        if opt.limit and len(rows) >= opt.limit:
            break
    write_csv(opt.out/'inbreast_grouped.csv', rows, ['patient_id','image_id','split',label,'finding_categories',*COORDS])
    write_csv(opt.out/'preprocessing_audit.csv', audit, ['image_id','dicom','status','detail','crop','lesion_count','lesion','annotation_mode'])
    # Require manual resolution of any failures before evaluation.
    errors = sum(r['status']=='error' for r in audit)
    if errors or not rows or (opt.limit and len(rows) < opt.limit):
        raise SystemExit(f'Incomplete preparation: {len(rows)} images, {errors} errors. Review audit; do not evaluate yet.')
    (opt.out/'preparation.json').write_text(json.dumps({
        'lesion': opt.lesion, 'label': label, 'annotation_mode': annotation_mode,
        'image_count': len(rows), 'limit': opt.limit, 'positive_only': True,
        'width': WIDTH, 'height': HEIGHT,
    }, indent=2))
    (opt.out/'READY.txt').write_text(f'{len(rows)} images; {annotation_mode}-positive only; limit={opt.limit}\n')
    print(f'Prepared {len(rows)} images. Inspect previews and audit in {opt.out}')


if __name__ == '__main__':
    main()
