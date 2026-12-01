# 边缘支归因三臂（a0 配方，plain U-Net）：基线 / 边缘支 / 边缘支+距离项
#
# 2026-11-25 用户指令：表 2 只比"基线 → 边缘 → 边缘+损失"三档，SGD 两条日程臂不进表；
# 并要在 Zhongnan 上补跑边缘支。因此这里四条臂全部走 a0 默认（AdamW 1e-4 + cosine + 100 ep + clip 1），
# 不再叠 SGD。基线不重跑，取现成 a0 读数（SPARC 88.831、Zhongnan 90.472）。
#
# 顺序：SPARC 边缘 → SPARC 边缘+距离 → Zhongnan 边缘 → Zhongnan 边缘+距离（逐个串行，单进程）
# 距离项 = --edge_dist_mode dtpen --edge_dist_w 0.3 --edge_dist_sigma 2.0；
# 边缘支 = --edge_branch 1 --edge_branch_w 1.0 --edge_kernel 3（沿用既有默认 edge_w 0.4）。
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
$statusPath = Join-Path $logDir "queue_c2d_edge_attrib_status.csv"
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
            "--max_epochs", "100", "--eval_test_every", "0")
$unet = @("--arch", "unet", "--unet_style", "plain", "--unet_base", "64")
$eb = @("--edge_branch", "1", "--edge_branch_w", "1.0", "--edge_kernel", "3")
$ed = @("--edge_dist_mode", "dtpen", "--edge_dist_w", "0.3", "--edge_dist_sigma", "2.0")

$jobs = @(
    @{ n = "1"; name = "ED-PUNET-SPARC-EB-A0";         args = $common + $unet + $eb + @("--subset", "SPARC") },
    @{ n = "2"; name = "ED-PUNET-SPARC-EB-DTPEN-A0";   args = $common + $unet + $eb + $ed + @("--subset", "SPARC") },
    @{ n = "3"; name = "ED-PUNET-ZN-EB-A0";            args = $common + $unet + $eb + @("--subset", "Zhongnan") },
    @{ n = "4"; name = "ED-PUNET-ZN-EB-DTPEN-A0";      args = $common + $unet + $eb + $ed + @("--subset", "Zhongnan") }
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
Write-Host "[ed_attrib] queue finished"