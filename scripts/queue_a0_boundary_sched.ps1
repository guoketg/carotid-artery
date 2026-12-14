# A0 + lists_official：Boundary Loss 的动态权重（2026-11-27 导师要求）
#
# 导师意见：强化距离的损失权重应当「开始时小、快结束时大」，不能全程固定。
# 本队列给 Boundary 单挂的四格换成线性 ramp：w_B 从第 5% epoch 起、到 70% 处由 0 升到 5.0，
# 之后保持 5.0。前 5% epoch 下 w=0，等同纯区域损失（BCE+Dice），先把前景撑起来，
# 正好对应 Kervadec 论文里「Boundary 不能单独训练、必须先由区域损失进入前景盆地」的前提。
#
# 四臂（约 75 min，排在 queue_a0_boundary_matrix.ps1 之后）：
#   A0-PUNET-SPARC-bl-sch / A0-PUNET-ZN-bl-sch
#   A0-R50DC-SPARC-bl-sch / A0-R50DC-ZN-bl-sch
# 与正在跑的固定 w_B=5.0 四臂同格成对，直接回答「动态权重是否优于固定权重」。
#
# 用法：
#   powershell -ExecutionPolicy Bypass -File scripts\queue_a0_boundary_sched.ps1 -DryRun
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 45

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$statusPath = Join-Path $logDir "queue_a0_boundary_sched_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}

$unet = @("--arch", "unet", "--unet_style", "plain", "--unet_base", "64")
$r50  = @("--arch", "baseline", "--vit_layers", "0")
$bl   = @("--loss", "boundary", "--bl_base", "bce_dice_sum", "--bl_w", "5.0",
          "--bl_sched", "linear", "--bl_w0", "0.0", "--bl_w1", "5.0",
          "--bl_ramp_start", "0.05", "--bl_ramp_frac", "0.65")
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

function Common() {
    @("train.py", "--dataset", "Carotid",
      "--list_dir", "./lists/lists_official",
      "--recipe", "a0",
      "--seed", "42", "--batch_size", "8", "--grad_accum", "1",
      "--max_epochs", "100", "--eval_test_every", "0")
}

$jobs = @(
    @{ n = "1"; name = "A0-PUNET-SPARC-bl-sch"; args = (Common) + $unet + @("--subset", "SPARC")    + $bl },
    @{ n = "2"; name = "A0-PUNET-ZN-bl-sch";    args = (Common) + $unet + @("--subset", "Zhongnan") + $bl },
    @{ n = "3"; name = "A0-R50DC-SPARC-bl-sch"; args = (Common) + $r50  + @("--subset", "SPARC")    + $bl },
    @{ n = "4"; name = "A0-R50DC-ZN-bl-sch";    args = (Common) + $r50  + @("--subset", "Zhongnan") + $bl }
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
Write-Host "[a0_boundary_sched] queue finished"
