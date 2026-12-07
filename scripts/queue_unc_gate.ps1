# 不确定性门控四臂（2026-12-07 用户指派）：CCFR UncertaintyGate 单变量移植，
# 叠在当前最佳结构 FGR-Cross split 之上，覆盖 {R50, 标准 U-Net} × {SPARC, Zhongnan}。
# 判定：对各格 split 基线（seed 42）看 ΔDice >= +0.5 且 ΔHD <= -0.1 才算叠加生效。
#   参照：R50×SPARC 90.729 / 0.143 / 0.721；R50×ZN 92.346 / 0.120 / 0.523
#         UNet×SPARC 90.32 / 0.149 / 0.77；UNet×ZN 91.55 / 0.132 / 0.56
# 排位：p=0（低于未登记队列的 1），等所有在跑/已排队的任务收口后再接卡，单进程独占。
#
# 用法：powershell -ExecutionPolicy Bypass -File scripts\queue_unc_gate.ps1 -DryRun
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
Add-Type -Namespace Win32 -Name PowerUncG -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
"@
[Win32.PowerUncG]::SetThreadExecutionState([uint32]"0x80000000" -bor [uint32]1) | Out-Null

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 0

$statusPath = Join-Path $logDir "queue_unc_gate_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}

$r50 = @("--arch", "baseline", "--vit_layers", "0")
$unet = @("--arch", "unet", "--unet_style", "plain", "--unet_base", "64")
$split = @("--fgr", "1", "--fgr_pos", "dec", "--fgr_mode", "whole",
           "--fgr_cross", "1", "--fgr_band", "split")
function Common() {
    @("train.py", "--dataset", "Carotid",
      "--list_dir", "./lists/lists_official",
      "--recipe", "a0",
      "--seed", "42", "--batch_size", "8", "--grad_accum", "1",
      "--eval_test_every", "0")
}

$jobs = @(
    @{ n = "1"; name = "UG-SMOKE-UNET";
       args = (Common) + @("--max_epochs", "1", "--tag", "UG_SMOKE_UNET") + $unet + $split + @("--subset", "SPARC", "--unc_gate", "1") },
    @{ n = "2"; name = "UG-R50-SPARC";
       args = (Common) + @("--max_epochs", "100", "--tag", "UG_R50_SPARC") + $r50 + $split + @("--subset", "SPARC", "--unc_gate", "1") },
    @{ n = "3"; name = "UG-R50-ZN";
       args = (Common) + @("--max_epochs", "100", "--tag", "UG_R50_ZN") + $r50 + $split + @("--subset", "Zhongnan", "--unc_gate", "1") },
    @{ n = "4"; name = "UG-UNET-SPARC";
       args = (Common) + @("--max_epochs", "100", "--tag", "UG_UNET_SPARC") + $unet + $split + @("--subset", "SPARC", "--unc_gate", "1") },
    @{ n = "5"; name = "UG-UNET-ZN";
       args = (Common) + @("--max_epochs", "100", "--tag", "UG_UNET_ZN") + $unet + $split + @("--subset", "Zhongnan", "--unc_gate", "1") }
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
    if ($code -ne 0) { Write-Host "[stop] $($job.name) 非零退出，队列停止，请看 $jobLog"; break }
}
Write-Host "[unc_gate] queue finished"
