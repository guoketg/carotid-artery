# R50 骨干的新实验（bs16）：Stage A R50-FCCF 100ep，Stage B +Tail-CVaR 15ep。
# 先等 U-Net 的 3-seed Tail 队列结束，再开始。
$ErrorActionPreference = "Continue"
$py        = 'E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe'
$root      = 'E:\mkl\code\python_code\carotid-artery'
$modelRoot = 'E:\mkl\code\python_code\model\TU_Carotid224'
$logDir    = Join-Path $root 'logs\queue'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

function Test-UnetTailRunning {
    $procs = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'"
    foreach ($p in $procs) {
        if ($p.ProcessId -ne $PID -and $p.CommandLine -like '*run_unet32_tailcvar_3seed*') { return $true }
    }
    return $false
}
function Wait-GpuFree {
    while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*train.py*' }) { Start-Sleep -Seconds 15 }
}

while (Test-UnetTailRunning) {
    Write-Output '[wait] unet tail 3seed still running...'
    Start-Sleep -Seconds 30
}

foreach ($seed in 42, 317, 1029) {
    foreach ($sub in 'SPARC', 'Zhongnan') {
        Wait-GpuFree
        $t0 = Get-Date
        Write-Output "[run] R50-FCCF-bs16 $sub s$seed"
        Push-Location $root
        & $py train.py --dataset Carotid --list_dir ./lists/lists_official --recipe a0 --arch baseline --vit_layers 0 --allow_legacy_tu 0 --batch_size 16 --grad_accum 1 --max_epochs 100 --eval_test_every 0 --fgr 1 --fgr_pos dec --fgr_mode whole --fgr_cross 1 --fgr_band split --loss bce_dice_sum --subset $sub --seed $seed --tag r50bs16_fccf *> (Join-Path $logDir "r50bs16_fccf_${sub}_s${seed}.log")
        $c1 = $LASTEXITCODE
        Pop-Location
        if ($c1 -ne 0) { Write-Output "[skip] FCCF failed $sub s$seed"; continue }

        $d = Get-ChildItem $modelRoot -Directory | Where-Object { $_.Name -like '*r50bs16_fccf*' -and $_.Name -match "_s${seed}_${sub}_" -and $_.LastWriteTime -ge $t0 } | Sort-Object LastWriteTime -Descending | Select-Object -First 1
        if (-not $d) { Write-Output "[skip] no dir $sub s$seed"; continue }
        $ck = Join-Path $d.FullName 'best_model.pth'
        if (-not (Test-Path $ck)) { Write-Output "[skip] no ckpt $sub s$seed"; continue }

        Wait-GpuFree
        Write-Output "[run] R50-TailCvar-bs16 $sub s$seed"
        Push-Location $root
        & $py train.py --dataset Carotid --list_dir ./lists/lists_official --recipe a0 --arch baseline --vit_layers 0 --allow_legacy_tu 0 --batch_size 16 --grad_accum 1 --max_epochs 15 --eval_test_every 0 --fgr 1 --fgr_pos dec --fgr_mode whole --fgr_cross 1 --fgr_band split --loss tailcvar --tc_w_mean 0.5 --tc_w_tail 1.0 --tc_q 0.2 --tc_warmup 4 --tc_ema 0.9 --base_lr 1e-5 --subset $sub --seed $seed --init_ckpt $ck --tag r50bs16_tailcvar *> (Join-Path $logDir "r50bs16_tail_${sub}_s${seed}.log")
        Pop-Location
        Write-Output "[done] R50 $sub s$seed exit=$LASTEXITCODE"
    }
}
Write-Output '[queue_r50bs16_tailcvar] finished'
