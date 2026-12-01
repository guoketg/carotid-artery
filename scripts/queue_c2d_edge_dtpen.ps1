# 边缘支 + dtpen 距离项（2026-11-25 恢复 11-24 19:05 挂起但未跑成的臂 ED-PUNET-SPARC-EB-DTPEN-SGD200）
#
# 背景：11-24 19:05 这条臂曾用 launcher_edge_dist.log 挂过，全程 busy 等待 A0 队列，
# 19:09 前后进程被外部终止，没起过 trainer、状态表里没有任何一行。11-25 09:5x 按用户指令重建。
#
# 口径说明（与 a0 单变量不同，这里是有意叠加）：宿主仍是 PlainUNet base64，训练配方 a0，
# 但在其上加 --edge_branch 1 (+10.10M) 与 --edge_dist_mode dtpen 距离项，
# 优化器沿用 SGD 1e-2 + poly + 200 ep（与 SGD-PUNET-SPARC-E200 那条对照臂同日程），
# 所以这条臂**不能**与 a0 基线 88.831 做一对一结构对比，
# 它的对照对象是 SGD-PUNET-SPARC-E200（89.03 / 0.174 / 0.92 / 2.4）。
#
# OOM 自动回退 bs4+ga2（等效 8），status.csv 里带 @bs4。
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 3

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$statusPath = Join-Path $logDir "queue_c2d_edge_dtpen_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

function Set-BsGa([string[]]$a, [string]$bs, [string]$ga) {
    $out = @($a)
    for ($i = 0; $i -lt $out.Count - 1; $i++) {
        if ($out[$i] -eq "--batch_size") { $out[$i + 1] = $bs }
        elseif ($out[$i] -eq "--grad_accum") { $out[$i + 1] = $ga }
    }
    return , $out
}

$common = @("train.py", "--dataset", "Carotid",
            "--list_dir", "./lists/lists_official",
            "--recipe", "a0",
            "--seed", "42", "--batch_size", "8", "--grad_accum", "1",
            "--eval_test_every", "0")
$unet = @("--arch", "unet", "--unet_style", "plain", "--unet_base", "64")
$cfg = @("--edge_branch", "1", "--edge_branch_w", "1.0", "--edge_kernel", "3",
         "--edge_dist_mode", "dtpen", "--edge_dist_w", "0.3", "--edge_dist_sigma", "2.0")
$sgd = @("--optim", "sgd", "--base_lr", "0.01", "--wd", "1e-4",
         "--sched", "poly", "--clip_grad", "0")

$jobs = @(
    @{ n = "1"; name = "ED-PUNET-SPARC-EB-DTPEN-SGD200"; args = $common + $unet + $cfg + $sgd + @("--subset", "SPARC", "--max_epochs", "200") }
)

foreach ($job in $jobs) {
    if ($Only -and ($Only -split '[,;\s]+') -notcontains $job.n) { continue }
    while (-not $DryRun -and ((Get-TrainingProcess) -or (Get-OtherQueue))) {
        Write-Host "[$($job.name)] busy, waiting 60s... blocked by: $(Get-BlockReason)"
        Start-Sleep -Seconds 60
    }
    if (-not $DryRun) {
        while (-not (Wait-GpuQuiet -QuietSec 10)) {
            Write-Host "[$($job.name)] gpu not quiet (train.py reappeared), retry in 30s"
            Start-Sleep -Seconds 30
        }
    }
    Write-Host "[$($job.name)] $Python $($job.args -join ' ')"
    if ($DryRun) { continue }

    $lock = Enter-LaunchLock
    $safe = ($job.name -replace '-', '_').ToLower()
    $ts = Get-Date -Format "yyyyMMdd_HHmmss"
    $jobLog = Join-Path $logDir "${safe}_$ts.log"
    $start = Get-Date
    Push-Location $Root
    & $Python @($job.args) *> $jobLog
    $code = $LASTEXITCODE
    Pop-Location

    if ($code -ne 0 -and (Select-String -Path $jobLog -Pattern "out of memory" -Quiet)) {
        Write-Host "[$($job.name)] OOM, retry bs4+ga2"
        $retry = Set-BsGa $job.args "4" "2"
        $jobLog2 = Join-Path $logDir "${safe}_bs4_$ts.log"
        & $Python @retry *> $jobLog2
        $code = $LASTEXITCODE
        $jobLog = $jobLog2
        $safe = "${safe}@bs4"
    }

    $end = Get-Date
    Exit-LaunchLock -LockPath $lock
    $minutes = [math]::Round(($end - $start).TotalMinutes, 1)
    "$($safe),$start,$end,$minutes,$code,$jobLog" |
        Out-File -FilePath $statusPath -Append -Encoding utf8
    Write-Host "[$($job.name)] end exit=$code ${minutes}min"
}
Write-Host "[ed_dtpen] queue finished"