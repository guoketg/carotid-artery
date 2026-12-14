# 承接 queue_unet_sdfres_fill.ps1：等 4 个 FCCF（s317/s1029 × SPARC/ZN）跑完后，
# 用各自的 FCCF checkpoint 初始化 15 epoch SFT，保证 seed 配对独立。
$ErrorActionPreference = "Continue"
$py        = 'E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe'
$root      = 'E:\mkl\code\python_code\carotid-artery'
$modelRoot = 'E:\mkl\code\python_code\model\TU_Carotid224'
$logDir    = Join-Path $root 'logs\queue'
$fccfCsv   = Join-Path $logDir 'unet_sdfres_fill_status.csv'
$sftCsv    = Join-Path $logDir 'unet_sft_owninit_status.csv'
if (-not (Test-Path $sftCsv)) { 'seed,subset,exit,minutes' | Out-File -FilePath $sftCsv -Encoding utf8 }

# 等 FCCF 的 4 行记录写完（最多等 6 小时）
$deadline = (Get-Date).AddHours(6)
while ((Get-Date) -lt $deadline) {
    if (Test-Path $fccfCsv) {
        $n = (Get-Content $fccfCsv | Measure-Object -Line).Lines - 1
        if ($n -ge 4) { break }
    }
    Start-Sleep -Seconds 60
}

function Wait-GpuFree {
    while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*train.py*' }) { Start-Sleep -Seconds 15 }
}

foreach ($seed in 317, 1029) {
    foreach ($sub in 'SPARC', 'Zhongnan') {
        $d = Get-ChildItem $modelRoot -Directory | Where-Object { $_.Name -match "_s${seed}_${sub}_.*sdfres_ctrl" } | Sort-Object LastWriteTime -Descending | Select-Object -First 1
        if (-not $d) { Write-Output "[skip] no FCCF dir s$seed $sub"; continue }
        $ck = Join-Path $d.FullName 'best_model.pth'
        if (-not (Test-Path $ck)) { Write-Output "[skip] no ckpt s$seed $sub"; continue }
        Wait-GpuFree
        $tag = if ($sub -eq 'SPARC') { 'unet_sft_owninit_sparc' } else { 'unet_sft_owninit_zn' }
        $t0 = Get-Date
        Write-Output "[run] SFT own-init s$seed $sub from $($d.Name)"
        Push-Location $root
        & $py train.py --dataset Carotid --list_dir ./lists/lists_official --recipe a0 --arch unet --unet_style res --unet_base 64 --batch_size 8 --grad_accum 1 --max_epochs 15 --eval_test_every 0 --select_val 1 --fgr 1 --fgr_pos dec --fgr_mode whole --fgr_cross 1 --fgr_band split --loss bce_dice_sum --base_lr 1e-5 --sdf none --subset $sub --seed $seed --init_ckpt $ck --tag $tag *> (Join-Path $logDir "unet_sft_owninit_${sub}_s${seed}.log")
        $ec = $LASTEXITCODE
        Pop-Location
        $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
        "$seed,$sub,$ec,$mins" | Out-File -FilePath $sftCsv -Append -Encoding utf8
        Write-Output "[done] SFT own-init s$seed $sub exit=$ec ${mins}min"
    }
}
Write-Output '[unet_sft_owninit] finished'
