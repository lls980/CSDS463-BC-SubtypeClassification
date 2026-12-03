# Exploratory (planned after the main results): whole image + FPN-MIL max heatmap as a 2nd input channel,
# three seeds, all other settings as whole_v1 / whole_s43 / whole_s44. Run from the 1projectfinal folder after
#   .venv\Scripts\python.exe -I scripts\prepare_heatmap_channel.py
$py = ".venv\Scripts\python.exe"
foreach ($r in @(@{ run = 'whole_hm_v1'; seed = 42 }, @{ run = 'whole_hm_s43'; seed = 43 }, @{ run = 'whole_hm_s44'; seed = 44 })) {
    $log = "results\logs\$($r.run).log"
    "$(Get-Date -Format 'HH:mm') start $($r.run)"
    & $py scripts\train_classifier.py --mode whole_hm --seed $r.seed --run $r.run *> $log
    "$(Get-Date -Format 'HH:mm') done  $($r.run) (exit $LASTEXITCODE): $(Select-String -Path $log -Pattern 'pooled over' | ForEach-Object { $_.Line })"
}
"ALL RUNS DONE"
