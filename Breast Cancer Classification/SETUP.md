# Project 2 setup (subtype classification on CMMD)

## Layout
```
1projectfinal/
├── .venv/                              Python 3.11 venv (PyTorch 2.6.0 + CUDA 12.4)
├── CMMD_images/cmmd/<PatientID>/...    5,202 CMMD DICOMs (1,775 patients, 21.3 GB), from NCI Imaging Data Commons
├── CMMD_clinicaldata_revision.xlsx     CMMD clinical table (TCIA): side, age, abnormality, benign/malignant, subtype
├── data/
│   ├── cmmd_images_all.csv             one row per DICOM (patient, side, view CC/MLO, size, clinical labels)
│   ├── cmmd_subtype_patients.csv       749 subtype patients, `luminal` label (1 = Luminal A/B) and `fold` (0-4)
│   └── cmmd_subtype_images.csv         1,498 images (CC + MLO) of the subtype patients, with labels and fold
├── external/molsub-main/               Luo et al. 2025 code (DenseNet121-CBAM), github.com/LemonWei111/molsub
│   ├── png_1520x912/                   preprocessed subtype images (breast crop, chest wall left, 1520 x 912 canvas)
│   └── cmmd_subtype_images_png.csv     subtype images + PNG path + crop/flip/scale (to map PNG coords back to DICOM)
├── results/<run>/                      per-run args, per-fold history/checkpoints, patient-level test predictions, metrics
├── scripts/
│   ├── build_cmmd_tables.py            builds the three CSVs above
│   ├── smoke_test_env.py               one GPU training step of DenseNet121-CBAM on a CMMD image
│   ├── baseline_clinical.py            age + lesion-type logistic regression (no images)
│   ├── preprocess_cmmd.py              DICOM -> PNG preprocessing (subtype cohort, or --all)
│   ├── train_classifier.py             5-fold CV classifier; --mode whole / center / random / roi
│   └── eval_utils.py                   AUC + bootstrap CI and threshold metrics
└── requirements-lock.txt               exact package versions (pip freeze)
```

## Recreate the environment
```
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

## Notes
- Folds are patient-level and stratified on the 4-class subtype (seed 42); each fold has ~150 patients, ~70% Luminal.
- CMMD DICOMs are 8-bit, 2294 x 1914. View (CC/MLO) is in the View Code Sequence, not ViewPosition.
- 1,458 images have no clinical row: they are the contralateral (unlabeled) breast of each patient.
- `cv2.imread` / `cv2.imwrite` silently fail on this project's path (it contains Chinese characters). Use
  `imread_unicode` / `imwrite_unicode` from `scripts/preprocess_cmmd.py`.
- Heatmap ROIs for `--mode roi` go in a CSV with columns `png, x_min, y_min, x_max, y_max`, in pixel coordinates of
  the 1520 x 912 PNG (after flipping). Luo et al.'s 100 px margin is added by the training script (`--margin`).
- FPN-MIL heatmaps from Lauren: `aggregated_heatmaps/aggregated_heatmaps/<png stem>_{mass,calc}.npy`, float32
  **1536 x 1024** (not 1520 x 912), min-max normalised, zero outside dense tissue. They are the PNG zero-padded at the
  bottom/right, so `heatmap[:1520, :912]` lines up with the PNG (checked by overlay, `results/heatmap_check/`).
- `scripts/heatmap_to_roi.py` turns them into ROI CSVs in `data/rois/`:
  - peak search on the smoothed map inside the breast (eroded by 25 px);
  - box = the component above 0.5 x peak, capped at 448 px.
  - `roi_peak_*` -> train with `--roi-size fixed` (448 px crop at the peak, same size as the center/random controls);
    `roi_box_*` -> `--roi-size box` (box + 100 px margin, Luo et al.).
- `scripts/compare_runs.py` compares finished runs (paired bootstrap); `scripts/plot_rois.py` draws ROI examples;
  `scripts/late_fusion_check.py` averages the predictions of two finished runs (no training).
- `--mode fusion` (needs `--roi-csv`): whole-image branch + ROI branch, concatenated features, auxiliary per-branch
  losses (`--aux-weight 0.5`). Run `fusion_box_max_v1` uses `data/rois/roi_box_max.csv --roi-size box`.
- Two local patches in `external/molsub-main` make optional imports non-fatal on Windows (no C++ compiler):
  `radiomics` in data_process.py (only used by extract_radiomics) and `ml_insights` in model.py (only in commented code).
- `scripts/final_analysis.py` (clinical + image logistic regression, summary table, error analysis, ROC figure) and
  `scripts/plot_cases.py` (correct / wrong example cases) write to `results/final/`.
- Robustness: `scripts/run_robustness.ps1` (seeds 43/44 of whole, centre, box ROI; 448 px box ROI, needs ~6 GB GPU) and
  `scripts/run_frozen_seeds.ps1` (frozen-branch fusion for seeds 43/44; run after the first), then
  `scripts/seed_analysis.py` (per-seed AUC, mean ± SD, 3-seed ensembles, paired tests) writes to `results/robustness/`.
  `train_classifier.py --input-size 448` changes the crop input size (default 224).
- Exploratory heatmap channel: `.venv\Scripts\python.exe -I scripts\prepare_heatmap_channel.py` writes
  `data/heatmap_channel_max_512x320.npz`; then `scripts/run_whole_hm.ps1` trains `--mode whole_hm` (whole image + heatmap
  as a 2nd input channel, zero-initialised) for seeds 42/43/44; `seed_analysis.py` section 4d compares it with whole.
- Final figures: `scripts/plot_main_results.py` (3-seed ensemble AUC chart, `results/final/main_results.png`) and
  `scripts/plot_inputs.py` (the four inputs on one example, `results/final/inputs.png`); run after `seed_analysis.py`.
  `scripts/plot_confusion.py`: confusion matrices of whole vs whole + heatmap channel (mean probability of the 3
  seeds, threshold 0.5), `results/final/confusion.png`.
