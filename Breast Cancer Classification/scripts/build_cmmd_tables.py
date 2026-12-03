"""Build CMMD image index, the molecular-subtype cohort, and patient-level 5-fold splits.

Usage (from the 1projectfinal folder):
    .venv\\Scripts\\python.exe scripts\\build_cmmd_tables.py

Outputs (data/):
    cmmd_images_all.csv        one row per DICOM: patient, side, view, size, labels from the clinical table
    cmmd_subtype_images.csv    images of the 749 subtype patients, with subtype labels and fold
    cmmd_subtype_patients.csv  one row per subtype patient, with fold
"""
import os
import glob
from pathlib import Path

import pandas as pd
import pydicom
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / 'CMMD_images' / 'cmmd'
CLINICAL = ROOT / 'CMMD_clinicaldata_revision.xlsx'
OUT = ROOT / 'data'
SEED = 42
N_FOLDS = 5

VIEW_MAP = {'cranio-caudal': 'CC', 'medio-lateral oblique': 'MLO'}
LUMINAL = {'Luminal A', 'Luminal B'}


def read_header(path):
    ds = pydicom.dcmread(path, stop_before_pixels=True)
    view_meaning = ''
    if 'ViewCodeSequence' in ds and len(ds.ViewCodeSequence):
        view_meaning = str(ds.ViewCodeSequence[0].get('CodeMeaning', '')).strip().lower()
    return {
        'patient_id': str(ds.PatientID),
        'side': str(ds.get('ImageLaterality', '')),
        'view': VIEW_MAP.get(view_meaning, view_meaning or 'UNKNOWN'),
        'rows': int(ds.Rows),
        'cols': int(ds.Columns),
        'path': os.path.relpath(path, ROOT),
    }


def main():
    OUT.mkdir(exist_ok=True)

    files = sorted(glob.glob(str(IMG_DIR / '**' / '*.dcm'), recursive=True))
    images = pd.DataFrame([read_header(f) for f in files])
    print(f'DICOM files: {len(images)}  patients: {images.patient_id.nunique()}')
    print('views:', images.view.value_counts().to_dict(), ' sides:', images.side.value_counts().to_dict())

    clin = pd.read_excel(CLINICAL).rename(columns={'ID1': 'patient_id', 'LeftRight': 'side', 'Age': 'age'})
    images = images.merge(clin[['patient_id', 'side', 'age', 'abnormality', 'classification', 'subtype']],
                          on=['patient_id', 'side'], how='left')
    print('images without a matching clinical row:', int(images.classification.isna().sum()))
    images.to_csv(OUT / 'cmmd_images_all.csv', index=False)

    # Subtype cohort: one clinical row per patient (749 patients, one side each)
    pats = clin[clin.subtype.notna()].copy()
    assert pats.patient_id.is_unique, 'expected one subtype row per patient'
    pats['luminal'] = pats.subtype.isin(LUMINAL).astype(int)  # 1 = Luminal A/B, 0 = HER2-enriched / triple negative

    # Patient-level folds, stratified on the 4-class subtype so both the binary and 4-class tasks stay balanced
    pats['fold'] = -1
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for k, (_, test_idx) in enumerate(skf.split(pats, pats.subtype)):
        pats.iloc[test_idx, pats.columns.get_loc('fold')] = k
    pats.to_csv(OUT / 'cmmd_subtype_patients.csv', index=False)

    sub_imgs = images.merge(pats[['patient_id', 'side', 'luminal', 'fold']], on=['patient_id', 'side'], how='inner')
    sub_imgs.to_csv(OUT / 'cmmd_subtype_images.csv', index=False)

    # Sanity checks
    per_pat = sub_imgs.groupby('patient_id').view.apply(lambda v: tuple(sorted(v)))
    print(f'subtype patients: {len(pats)}  subtype images: {len(sub_imgs)}')
    print('views per subtype patient:', per_pat.value_counts().to_dict())
    print('\nPatients per fold and subtype:')
    print(pd.crosstab(pats.fold, pats.subtype, margins=True))
    print('\nLuminal fraction per fold:', pats.groupby('fold').luminal.mean().round(3).to_dict())


if __name__ == '__main__':
    main()
