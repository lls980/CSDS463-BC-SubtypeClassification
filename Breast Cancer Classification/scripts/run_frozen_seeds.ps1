# Frozen-branch fusion for the extra seeds (from the 1projectfinal folder), same settings as fusion_frozen_v1:
# branches loaded from the seed-43 / seed-44 whole-image and heatmap box ROI runs, only the head is trained.
$py = ".venv\Scripts\python.exe"
foreach ($s in 43, 44) {
    $run = "fusion_frozen_s$s"
    $log = "results\logs\$run.log"
    "$(Get-Date -Format 'HH:mm') start $run"
    & $py scripts\train_classifier.py --mode fusion --roi-csv data\rois\roi_box_max.csv --roi-size box `
        --init-from "whole_s$s" "roi_box_max_s$s" --freeze branches --aux-weight 0 --seed $s --run $run *> $log
    "$(Get-Date -Format 'HH:mm') done  $run (exit $LASTEXITCODE): $(Select-String -Path $log -Pattern 'pooled over' | ForEach-Object { $_.Line })"
}
"ALL RUNS DONE"
