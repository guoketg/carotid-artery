# 修正 U-Net 的 A0 分阶段微调：plain U-Net，每个 seed 从各自的 fgr A0 checkpoint 初始化，
# 只改 15 epoch + lr 1e-5，保持 --fgr 1（不额外加 cross/split），用于单变量隔离 SFT。
$ErrorActionPreference = "Continue"
$py        = 'E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe'
$root      = 'E:\mkl\code\python_code\carotid-artery'
$modelRoot = 'E:\mkl\code\python_code\model\TU_Carotid224'
$logDir    = Join-Path $root 'logs\queue'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$statusCsv = Join-Path $logDir 'unet_a0_sft_fix_status.csv'
if (-not (Test-Path $statusCsv)) { 'seed,subset,exit,minutes' | Out-File -FilePath $statusCsv -Encoding utf8 }

function Wait-GpuFree {
    while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*train.py*' }) { Start-Sleep -Seconds 15 }
}

foreach ($seed in 42, 317, 1029) {
    foreach ($sub in 'SPARC', 'Zhongnan') {
        $d = Get-ChildItem $modelRoot -Directory | Where-Object { $_.Name -match "_s${seed}_${sub}_fgr_lbcedicesum_punet_a0rec" } | Select-Object -First 1
        if (-not $d) { Write-Output "[skip] no baseline dir s$seed $sub"; continue }
        $ck = Join-Path $d.FullName 'best_model.pth'
        if (-not (Test-Path $ck)) { Write-Output "[skip] no ckpt s$seed $sub"; continue }
        Wait-GpuFree
        Write-Output "[run] s$seed $sub SFT from $($d.Name)"
        Push-Location $root
        & $py train.py --dataset Carotid --list_dir ./lists/lists_official --recipe a0 --arch unet --unet_style plain --unet_base 64 --batch_size 8 --grad_accum 1 --max_epochs 15 --eval_test_every 0 --select_val 1 --fgr 1 --fgr_pos dec --fgr_mode whole --loss bce_dice_sum --base_lr 1e-5 --subset $sub --seed $seed --init_ckpt $ck --tag unet_a0_sft_fix *> (Join-Path $logDir "unet_a0_sft_fix_${sub}_s${seed}.log")
        $ec = $LASTEXITCODE
        Pop-Location
        "$seed,$sub,$ec,0" | Out-File -FilePath $statusCsv -Append -Encoding utf8
        Write-Output "[done] s$seed $sub exit=$ec"
    }
}
Write-Output '[unet_a0_sft_fix] finished'
