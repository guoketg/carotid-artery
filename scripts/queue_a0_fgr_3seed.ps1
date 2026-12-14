# A0 + lists_official：FGR 的 3-seed 补齐 + DDBE(lapf)+FGR 叠加验证（2026-11-25 用户指派）。
#
# 背景：2026-11-25 22:36 的跨中心探针批发现 FGR 在四个迁移格里全为正（vs baseline
#   +1.50 / +2.70 / +0.43 / +0.25），三格显著，且三格优于 DDBE(lapf)。要把它写成主结果，
#   单 seed(42) 不够，必须补 317/1029。
#
# 六臂（单变量、串行、每臂约 95 min，合计约 9.5 h）：
#   1. A0-PUNET-SPARC-fgr-s317     --seed 317  --fgr 1
#   2. A0-PUNET-ZN-fgr-s317        --seed 317  --fgr 1
#   3. A0-PUNET-SPARC-fgr-s1029    --seed 1029 --fgr 1
#   4. A0-PUNET-ZN-fgr-s1029       --seed 1029 --fgr 1
#   5. A0-PUNET-SPARC-ddbeLapF-fgr --ddbe 4 --ddbe_hf_op lapf --ddbe_nolf 1 --fgr 1（同点串联 ddbe→fgr）
#   6. A0-PUNET-ZN-ddbeLapF-fgr    同上（Zhongnan）
#
# 口径与 queue_a0_matrix.ps1 完全一致：--recipe a0 / lists_official / seed 42 那批的
#   bs8+ga1 / 100 ep / select_val 1（best-val）。seed 42 的 FGR 与基线已由 matrix 队列提供，
#   本队列不重跑，避免同格重复。
#
# 用法：
#   powershell -ExecutionPolicy Bypass -File scripts\queue_a0_fgr_3seed.ps1 -DryRun
#   powershell -ExecutionPolicy Bypass -File scripts\queue_a0_fgr_3seed.ps1 -Only 1,2
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 33

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$statusPath = Join-Path $logDir "queue_a0_fgr_3seed_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}

$unet = @("--arch", "unet", "--unet_style", "plain", "--unet_base", "64")
$fgr  = @("--fgr", "1")
$ddbeLapF = @("--ddbe", "4", "--ddbe_hf_op", "lapf", "--ddbe_nolf", "1")
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

function Common([int]$seed) {
    @("train.py", "--dataset", "Carotid",
      "--list_dir", "./lists/lists_official",
      "--recipe", "a0",
      "--seed", "$seed", "--batch_size", "8", "--grad_accum", "1",
      "--max_epochs", "100", "--eval_test_every", "0")
}

$jobs = @(
    @{ n = "1"; name = "A0-PUNET-SPARC-fgr-s317";    args = (Common 317)  + $unet + @("--subset", "SPARC") + $fgr },
    @{ n = "2"; name = "A0-PUNET-ZN-fgr-s317";       args = (Common 317)  + $unet + @("--subset", "Zhongnan") + $fgr },
    @{ n = "3"; name = "A0-PUNET-SPARC-fgr-s1029";   args = (Common 1029) + $unet + @("--subset", "SPARC") + $fgr },
    @{ n = "4"; name = "A0-PUNET-ZN-fgr-s1029";      args = (Common 1029) + $unet + @("--subset", "Zhongnan") + $fgr },
    @{ n = "5"; name = "A0-PUNET-SPARC-ddbeLapF-fgr"; args = (Common 42)  + $unet + @("--subset", "SPARC") + $ddbeLapF + $fgr },
    @{ n = "6"; name = "A0-PUNET-ZN-ddbeLapF-fgr";    args = (Common 42)  + $unet + @("--subset", "Zhongnan") + $ddbeLapF + $fgr }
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
Write-Host "[a0_fgr_3seed] queue finished"
