# 旧口径（SPARC U-Net 86% 那一代）下的 DDBE 只挂 lap 矩阵（2026-11-26 用户指派）
#
# 「原来的口径」= 200 epoch / bs4+ga2 / 0.5CE+0.5Dice / SGD 0.01 / lists_Carotid2D（SPARC 350-160、
#   Zhongnan 448-187）/ seed 1234 / U-Net 为旧残差版 --unet_style res（60.30 M，基线 86.5455）。
#   —— 不是 2026-11-21 起的 a0（bs8+ga1 / 100 ep / AdamW / lists_official / plain U-Net 28.95 M）。
#
# 臂（只挂 lap，不叠 RHD；DDBE 一律 lapf：全分辨率拉普拉斯、无低频，强制 nolf）：
#   1. 旧口径 U-Net  × SPARC  : --arch unet --unet_style res --ddbe 4 --ddbe_hf_op lapf --ddbe_nolf 1
#   2. 旧口径 R50    × SPARC  : --arch baseline --vit_layers 0 --bdfr_v2 1 --bdfr_wave_op lapf --bdfr_nolf 1
#   3. 旧口径 U-Net  × Zhongnan
#   4. 旧口径 R50    × Zhongnan
#
# 对照（现成，不重跑）：U-Net×SPARC 86.5455 / 0.22500 / HD 1.13618；R50×SPARC 90.4903 / 0.14473 / 0.7062。
#
# 用法：powershell -ExecutionPolicy Bypass -File scripts\queue_old_ddbe_lapf.ps1 -DryRun
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 7

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$statusPath = Join-Path $logDir "queue_old_ddbe_lapf_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}

$unetRes = @("--arch", "unet", "--unet_style", "res")
$r50     = @("--arch", "baseline", "--vit_layers", "0")
$ddbeU   = @("--ddbe", "4", "--ddbe_hf_op", "lapf", "--ddbe_nolf", "1")
$ddbeR   = @("--bdfr_v2", "1", "--bdfr_wave_op", "lapf", "--bdfr_nolf", "1")
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

function Common([string]$subset) {
    @("train.py", "--dataset", "Carotid",
      "--list_dir", "./lists/lists_Carotid2D",
      "--subset", $subset,
      "--seed", "1234", "--batch_size", "4", "--grad_accum", "2",
      "--max_epochs", "200", "--eval_test_every", "5")
}

$jobs = @(
    @{ n = "1"; name = "OLD-PUNET-SPARC-ddbe4-lapf"; args = (Common "SPARC")    + $unetRes + $ddbeU },
    @{ n = "2"; name = "OLD-R50DC-SPARC-ddbe4-lapf";  args = (Common "SPARC")    + $r50 + $ddbeR },
    @{ n = "3"; name = "OLD-PUNET-ZN-ddbe4-lapf";     args = (Common "Zhongnan") + $unetRes + $ddbeU },
    @{ n = "4"; name = "OLD-R50DC-ZN-ddbe4-lapf";     args = (Common "Zhongnan") + $r50 + $ddbeR }
)

foreach ($job in $jobs) {
    if ($Only -and ($Only -split '[,;\s]+') -notcontains $job.n) { continue }
    while (-not $DryRun -and ((Get-TrainingProcess) -or (Get-OtherQueue))) {
        Write-Host "[$($job.name)] busy, waiting 60s... blocked by: $(Get-BlockReason)"
        Start-Sleep -Seconds 60
    }
    Write-Host "[$($job.name)] $Python $($job.args -join ' ')"
    if ($DryRun) { continue }

    $lock = Enter-LaunchLock
    if (-not (Wait-GpuQuiet -QuietSec 8)) {
        Write-Host "[$($job.name)] gpu not quiet after lock, requeue"
        Exit-LaunchLock -LockPath $lock
        continue
    }
    $ts = Get-Date -Format "yyyyMMdd_HHmmss"
    $safe = ($job.name -replace '-', '_').ToLower()
    $jobLog = Join-Path $logDir "${safe}_$ts.log"
    $start = Get-Date
    Push-Location $Root
    & $Python @($job.args) *> $jobLog
    $code = $LASTEXITCODE
    Pop-Location
    $end = Get-Date
    Exit-LaunchLock -LockPath $lock
    $minutes = [math]::Round(($end - $start).TotalMinutes, 1)
    "$($job.name),$start,$end,$minutes,$code,$jobLog" |
        Out-File -FilePath $statusPath -Append -Encoding utf8
    Write-Host "[$($job.name)] end exit=$code ${minutes}min"
}
Write-Host "[old_ddbe_lapf] queue finished"
