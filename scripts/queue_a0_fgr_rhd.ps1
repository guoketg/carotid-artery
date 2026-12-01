# FGR(解码器四级) + RHD 组合四臂（2026-11-21，用户指派：把那张 2x2 消融表的范围按 FGR 跑一遍）。
#
# 表格行 -> 本仓队列的对应（同格）：
#   baseline            由 scripts\queue_a0_wrmm.ps1 的 base 臂提供（已落盘 12/12）
#   模块行（DDBE+lap）   -> 换成 FGR(dec)，在 scripts\queue_a0_matrix.ps1 的第 4 / 8 / 12 / 16 臂
#   RHD 行               在 scripts\queue_a0_matrix.ps1 的第 2 / 6 / 10 / 14 臂（U-Net I6 / R50 I2）
#   组合行（模块+RHD）   -> 本脚本新增 4 臂（FGR + RHD，U-Net I6 / R50 I2）
# 即：本表把「组合」那一行按 FGR 补齐，其余三行不重复跑（避免同参数重复建快照目录）。
#
# 口径与 queue_a0_matrix.ps1 逐字一致：--recipe a0 + lists_official + seed 42 + bs8/ga1 + 100 ep。
# 判定：对同格 FGR 单挂臂与 RHD 单挂臂各判一次可加性，主判 ΔDice >= +0.5 且 ΔHD <= -0.1 mm。
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 28

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$statusPath = Join-Path $logDir "queue_a0_fgr_rhd_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}

$common = @("train.py", "--dataset", "Carotid",
            "--list_dir", "./lists/lists_official",
            "--recipe", "a0",
            "--seed", "42", "--batch_size", "8", "--grad_accum", "1",
            "--max_epochs", "100", "--eval_test_every", "0")
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

$unet = @("--arch", "unet", "--unet_style", "plain", "--unet_base", "64")
$r50  = @("--arch", "baseline", "--vit_layers", "0")
$fgr  = @("--fgr", "1")

function RhdArgs([int]$iters) {
    @("--loss", "rhd", "--rhd_base", "bce_dice_sum",
      "--rhd_term", "sym", "--rhd_w", "0.5", "--rhd_iters", "$iters")
}

$jobs = @(
    @{ n = "1"; name = "A0-PUNET-SPARC-fgr-rhdI6";  args = $common + $unet + @("--subset", "SPARC")    + $fgr + (RhdArgs 6) },
    @{ n = "2"; name = "A0-R50DC-SPARC-fgr-rhdI2";  args = $common + $r50  + @("--subset", "SPARC")    + $fgr + (RhdArgs 2) },
    @{ n = "3"; name = "A0-PUNET-ZN-fgr-rhdI6";     args = $common + $unet + @("--subset", "Zhongnan") + $fgr + (RhdArgs 6) },
    @{ n = "4"; name = "A0-R50DC-ZN-fgr-rhdI2";     args = $common + $r50  + @("--subset", "Zhongnan") + $fgr + (RhdArgs 2) }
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
    $safe = ($job.name -replace '-', '_').toLower()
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
Write-Host "[a0_fgr_rhd] queue finished"
