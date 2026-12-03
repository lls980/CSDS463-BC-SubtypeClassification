# Robustness runs (from the 1projectfinal folder):
#   1. heatmap box ROI with a 448 px network input instead of 224 (does resolution matter?)
#   2. two extra seeds (43, 44) of whole image, centre crop and heatmap box ROI (v1 used seed 42)
# Same settings as v1 otherwise. Logs in results\logs\<run>.log
$py = ".venv\Scripts\python.exe"
$roi = @('--roi-csv', 'data\rois\roi_box_max.csv', '--roi-size', 'box')
$runs = @(
    @{ run = 'whole_s43';         a = @('--mode', 'whole', '--seed', '43') },
    @{ run = 'center_s43';         a = @('--mode', 'center', '--seed', '43') },
    @{ run = 'roi_box_max_s43';    a = @('--mode', 'roi') + $roi + @('--seed', '43') },
    @{ run = 'whole_s44';          a = @('--mode', 'whole', '--seed', '44') },
    @{ run = 'center_s44';         a = @('--mode', 'center', '--seed', '44') },
    @{ run = 'roi_box_max_s44';    a = @('--mode', 'roi') + $roi + @('--seed', '44') },
    # last: needs the most GPU memory (close games / other GPU programs first)
    @{ run = 'roi_box_max_448_v1'; a = @('--mode', 'roi') + $roi + @('--input-size', '448') }
)
foreach ($r in $runs) {
    $log = "results\logs\$($r.run).log"
    "$(Get-Date -Format 'HH:mm') start $($r.run)"
    & $py scripts\train_classifier.py @($r.a) --run $r.run *> $log
    "$(Get-Date -Format 'HH:mm') done  $($r.run) (exit $LASTEXITCODE): $(Select-String -Path $log -Pattern 'pooled over' | ForEach-Object { $_.Line })"
}
"ALL RUNS DONE"
