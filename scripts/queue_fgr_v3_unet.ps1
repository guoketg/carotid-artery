# FGR-Cross v3 首批六臂（2026-11-30 用户批准「先试一下」）
#
# v3 = 替代式三源门控融合：w 通道谱门 × m 对齐空间门（W_s/W_x 投影后逐位置点积），
# [x, hf_skip, lf_ctx] 动态加权后 concat + 1×1 静态混合；默认直接替代、正常初始化。
# 六臂 = {SPARC, Zhongnan} × {rep-single（默认）, res-single（残差零核对照）, rep-agg（级联聚合）}。
# 参照（a0 / seed 42 / 100 ep）：基线 88.831 / 0.175 / 0.8494（SPARC）、90.470 / 0.154 / 0.7220（ZN）；
# FGR 本体 90.204 / 0.7619（SPARC）、91.747 / 0.12914 / 0.5416（ZN）；
# 旧 Cross 90.290 / 0.149 / 0.730（SPARC）、91.730 / 0.130 / 0.560（ZN）。
# 判词：Dice ≥ +0.5 且 HD ≤ −0.1（对 a0 基线），并要求不劣于 FGR 本体与旧 Cross。
# 注意：agg 比 single 每级多一枚 C/2→C 横向 1×1（plain +174080），非参数量对齐对照，读数时登记。
# 冒烟：scripts\smoke_fgr_v3.py 13/13 PASS（2026-11-30）。
#
# 用法：powershell -ExecutionPolicy Bypass -File scripts\queue_fgr_v3_unet.ps1 -DryRun
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
Add-Type -Namespace Win32 -Name PowerFgrV3 -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
"@
[Win32.PowerFgrV3]::SetThreadExecutionState([uint32]"0x80000000" -bor [uint32]1) | Out-Null

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 16

$statusPath = Join-Path $logDir "queue_fgr_v3_unet_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}

$unet = @("--arch", "unet", "--unet_style", "plain", "--unet_base", "64")
function Common() {
    @("train.py", "--dataset", "Carotid",
      "--list_dir", "./lists/lists_official",
      "--recipe", "a0",
      "--seed", "42", "--batch_size", "8", "--grad_accum", "1",
      "--max_epochs", "100", "--eval_test_every", "0",
      "--fgr", "1", "--fgr_pos", "dec", "--fgr_mode", "whole", "--fgr_v3", "1")
}

$jobs = @(
    @{ n = "1"; name = "UNet-SPARC-v3-rep"; args = (Common) + $unet + @("--subset", "SPARC") },
    @{ n = "2"; name = "UNet-SPARC-v3-res"; args = (Common) + $unet + @("--subset", "SPARC", "--fgr_residual", "1") },
    @{ n = "3"; name = "UNet-SPARC-v3-agg"; args = (Common) + $unet + @("--subset", "SPARC", "--fgr_ctx", "agg") },
    @{ n = "4"; name = "UNet-ZN-v3-rep";     args = (Common) + $unet + @("--subset", "Zhongnan") },
    @{ n = "5"; name = "UNet-ZN-v3-res";     args = (Common) + $unet + @("--subset", "Zhongnan", "--fgr_residual", "1") },
    @{ n = "6"; name = "UNet-ZN-v3-agg";     args = (Common) + $unet + @("--subset", "Zhongnan", "--fgr_ctx", "agg") }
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
    Exit-LaunchLock -LockPath $lock
    $end = Get-Date
    $minutes = [math]::Round(($end - $start).TotalMinutes, 1)
    "$($job.name),$start,$end,$minutes,$code,$jobLog" |
        Out-File -FilePath $statusPath -Append -Encoding utf8
    Write-Host "[$($job.name)] end exit=$code ${minutes}min"
    if ($code -ne 0) { Write-Host "[stop] $($job.name) 非零退出，队列停止，请看 $jobLog"; break }
}
Write-Host "[fgr_v3_unet] queue finished"