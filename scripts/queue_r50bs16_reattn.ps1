# R50 bs16 的“纯再退火”对照：15ep、lr 1e-5、recipe a0，不加 CVaR。
# 目的：判断 Tail-CVaR 的增益是否只是“多训 15 轮 + 再退火”。
# 其余设置与 r50bs16_tailcvar 完全一致，只去掉 tailcvar 损失项。
$ErrorActionPreference = "Continue"
$py        = 'E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe'
$root      = 'E:\mkl\code\python_code\carotid-artery'
$modelRoot = 'E:\mkl\code\python_code\model\TU_Carotid224'
$logDir    = Join-Path $root 'logs\queue'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

function Test-PilotRunning {
    $procs = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'"
    foreach ($p in $procs) {
        if ($p.ProcessId -ne $PID -and $p.CommandLine -like '*run_freqmix_pilot*') { return $true }
    }
    return $false
}
function Wait-GpuFree {
    while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*train.py*' }) { Start-Sleep -Seconds 15 }
}

while (Test-PilotRunning) {
    Write-Output '[wait] freqmix pilot still running...'
    Start-Sleep -Seconds 30
}

foreach ($seed in 42, 317, 1029) {
    foreach ($sub in 'SPARC', 'Zhongnan') {
        $d = Get-ChildItem $modelRoot -Directory | Where-Object { $_.Name -like '*r50bs16_fccf*' -and $_.Name -match "_s${seed}_${sub}_" } | Sort-Object LastWriteTime -Descending | Select-Object -First 1
        if (-not $d) { Write-Output "[skip] no FCCF dir $sub s$seed"; continue }
        $ck = Join-Path $d.FullName 'best_model.pth'
        if (-not (Test-Path $ck)) { Write-Output "[skip] no ckpt $sub s$seed"; continue }

        Wait-GpuFree
        Write-Output "[run] R50-ReAnneal-bs16 $sub s$seed"
        Push-Location $root
        & $py train.py --dataset Carotid --list_dir ./lists/lists_official --recipe a0 --arch baseline --vit_layers 0 --allow_legacy_tu 0 --batch_size 16 --grad_accum 1 --max_epochs 15 --eval_test_every 0 --fgr 1 --fgr_pos dec --fgr_mode whole --fgr_cross 1 --fgr_band split --loss bce_dice_sum --base_lr 1e-5 --subset $sub --seed $seed --init_ckpt $ck --tag r50bs16_reattn *> (Join-Path $logDir "r50bs16_reattn_${sub}_s${seed}.log")
        Pop-Location
        Write-Output "[done] R50-ReAnneal $sub s$seed exit=$LASTEXITCODE"
    }
}
Write-Output '[queue_r50bs16_reattn] finished'
