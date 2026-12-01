# A0 + lists_official：基线（plain U-Net / R50+DecoderCup）的 3-seed 补齐（2026-11-26 用户指派）。
#
# 背景：FGR 的 3 seed（42/317/1029）已收口（UNet：跨中心 90.88±0.22 / 87.78±0.36），
#   但同表的 baseline 仍是 seed 42 单种子（域内 88.831 / 90.472，跨中心 89.55 / 84.85 …）。
#   主表要写"FGR 相对基线 +x（3 seed）"，基线也必须是 3 seed，否则配对检验里的方差不对等。
#
# 八臂（单变量、串行；seed 42 已有，不重跑）：
#   1. A0-PUNET-SPARC-base-s317     --seed 317
#   2. A0-PUNET-ZN-base-s317        --seed 317
#   3. A0-PUNET-SPARC-base-s1029    --seed 1029
#   4. A0-PUNET-ZN-base-s1029       --seed 1029
#   5. A0-R50DC-SPARC-base-s317     --arch baseline --vit_layers 0
#   6. A0-R50DC-ZN-base-s317        同上
#   7. A0-R50DC-SPARC-base-s1029    同上
#   8. A0-R50DC-ZN-base-s1029       同上
#
# 口径与 queue_a0_matrix.ps1 / 既有 s42 快照完全一致：--recipe a0、lists_official、
#   --loss lbcedicesum（BCE+Dice sum，1:1）、bs8+ga1、100 ep、select_val 1（best-val）。
#   快照名由 train.py 自动拼装，跑完按 naming 规则找 best_model.pth 做推理。
#
# 用法：
#   powershell -ExecutionPolicy Bypass -File scripts\queue_a0_base_3seed.ps1 -DryRun
#   powershell -ExecutionPolicy Bypass -File scripts\queue_a0_base_3seed.ps1 -Only 1,2
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 60

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$statusPath = Join-Path $logDir "queue_a0_base_3seed_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}

$unet = @("--arch", "unet", "--unet_style", "plain", "--unet_base", "64")
$r50  = @("--arch", "baseline", "--vit_layers", "0")
$base = @("--loss", "bce_dice_sum")   # 快照后缀会自动拼成 _lbcedicesum
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

function Common([int]$seed) {
    @("train.py", "--dataset", "Carotid",
      "--list_dir", "./lists/lists_official",
      "--recipe", "a0",
      "--seed", "$seed", "--batch_size", "8", "--grad_accum", "1",
      "--max_epochs", "100", "--eval_test_every", "0")
}

$jobs = @(
    @{ n = "1"; name = "A0-PUNET-SPARC-base-s317";   args = (Common 317)  + $unet + @("--subset", "SPARC") + $base },
    @{ n = "2"; name = "A0-PUNET-ZN-base-s317";      args = (Common 317)  + $unet + @("--subset", "Zhongnan") + $base },
    @{ n = "3"; name = "A0-PUNET-SPARC-base-s1029";  args = (Common 1029) + $unet + @("--subset", "SPARC") + $base },
    @{ n = "4"; name = "A0-PUNET-ZN-base-s1029";     args = (Common 1029) + $unet + @("--subset", "Zhongnan") + $base },
    @{ n = "5"; name = "A0-R50DC-SPARC-base-s317";   args = (Common 317)  + $r50 + @("--subset", "SPARC") + $base },
    @{ n = "6"; name = "A0-R50DC-ZN-base-s317";      args = (Common 317)  + $r50 + @("--subset", "Zhongnan") + $base },
    @{ n = "7"; name = "A0-R50DC-SPARC-base-s1029";  args = (Common 1029) + $r50 + @("--subset", "SPARC") + $base },
    @{ n = "8"; name = "A0-R50DC-ZN-base-s1029";     args = (Common 1029) + $r50 + @("--subset", "Zhongnan") + $base }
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
Write-Host "[a0_base_3seed] queue finished"
