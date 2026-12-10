# U-Net 全族按 base32/bs16 重跑（3 seed × 2 数据集）。
# 顺序：plain U-Net -> UNet++ -> XNet -> GobletNet -> FDFUNet。
# 每个 run 等 GPU 空闲再开始（单进程）。
$ErrorActionPreference = "Continue"
$py        = 'E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe'
$root      = 'E:\mkl\code\python_code\carotid-artery'
$logDir    = Join-Path $root 'logs\queue'
$statusCsv = Join-Path $logDir 'unet_family_base32_status.csv'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
if (-not (Test-Path $statusCsv)) { 'job,subset,seed,arch,exit,minutes' | Out-File -FilePath $statusCsv -Encoding utf8 }

function Wait-GpuFree {
    while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*train.py*' }) { Start-Sleep -Seconds 15 }
}

$archs = @(
    @{ name = 'unet';       extra = @('--arch','unet','--unet_style','plain','--unet_base','32') },
    @{ name = 'unetpp';     extra = @('--arch','unetpp','--unet_base','32') },
    @{ name = 'xnet';       extra = @('--arch','xnet','--unet_base','32') },
    @{ name = 'gobletnet';  extra = @('--arch','gobletnet','--unet_base','32') },
    @{ name = 'fdfunet';    extra = @('--arch','fdfunet','--unet_base','32') }
)

foreach ($a in $archs) {
    foreach ($seed in 42, 317, 1029) {
        foreach ($sub in 'SPARC', 'Zhongnan') {
            Wait-GpuFree
            $t0 = Get-Date
            $tag = "u32_$($a.name)_base"
            Write-Output "[run] $($a.name) base32 $sub s$seed"
            Push-Location $root
            & $py train.py --dataset Carotid --list_dir ./lists/lists_official --recipe a0 @($a.extra) --allow_legacy_tu 0 --batch_size 16 --grad_accum 1 --max_epochs 100 --eval_test_every 0 --loss bce_dice_sum --subset $sub --seed $seed --tag $tag *> (Join-Path $logDir "u32_$($a.name)_${sub}_s${seed}.log")
            $ec = $LASTEXITCODE
            Pop-Location
            $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes,1)
            "$($a.name),$sub,$seed,$($a.name),$ec,$mins" | Out-File -FilePath $statusCsv -Append -Encoding utf8
            Write-Output "[done] $($a.name) $sub s$seed exit=$ec ${mins}min"
        }
    }
}
Write-Output '[run_unet_family_base32] finished'
