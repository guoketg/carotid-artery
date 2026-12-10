# 补齐 U-Net FCCF（sdfres_ctrl 同配置）的 s317/s1029：res U-Net + fgrcsp + bce_dice_sum，a0，100ep。
# 与 s42 的 ..._s42_..._unet_full_sdfres_ctrl_sparc_... 逐项对齐，只换 seed。
$ErrorActionPreference = "Continue"
$py        = 'E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe'
$root      = 'E:\mkl\code\python_code\carotid-artery'
$logDir    = Join-Path $root 'logs\queue'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$statusCsv = Join-Path $logDir 'unet_sdfres_fill_status.csv'
if (-not (Test-Path $statusCsv)) { 'seed,subset,exit,minutes' | Out-File -FilePath $statusCsv -Encoding utf8 }

function Wait-GpuFree {
    while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*train.py*' }) { Start-Sleep -Seconds 15 }
}

foreach ($seed in 317, 1029) {
    foreach ($sub in 'SPARC', 'Zhongnan') {
        Wait-GpuFree
        $tag = if ($sub -eq 'SPARC') { 'full_sdfres_ctrl_sparc' } else { 'full_sdfres_ctrl_zn' }
        $t0 = Get-Date
        Write-Output "[run] sdfres_ctrl s$seed $sub"
        Push-Location $root
        & $py train.py --dataset Carotid --list_dir ./lists/lists_official --recipe a0 --arch unet --unet_style res --unet_base 64 --batch_size 8 --grad_accum 1 --max_epochs 100 --eval_test_every 0 --select_val 1 --fgr 1 --fgr_pos dec --fgr_mode whole --fgr_cross 1 --fgr_band split --loss bce_dice_sum --base_lr 1e-4 --sdf none --subset $sub --seed $seed --tag $tag *> (Join-Path $logDir "unet_sdfres_${sub}_s${seed}.log")
        $ec = $LASTEXITCODE
        Pop-Location
        $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
        "$seed,$sub,$ec,$mins" | Out-File -FilePath $statusCsv -Append -Encoding utf8
        Write-Output "[done] sdfres_ctrl s$seed $sub exit=$ec ${mins}min"
    }
}
Write-Output '[unet_sdfres_fill] finished'
