# FGR-Cross 在 U-Net 宿主上的四臂（2026-11-28 用户指派："扩展到 UNet 上"）
#
# 为什么要在 U-Net 上补这一组：FGR 本体在 U-Net 上是正的（SPARC 90.204 / HD 0.7619 对基线
# 88.831 / 0.8494；ZN 91.747 / 0.12914 / 0.5416 对 90.470 / 0.7220），在 R50 上则接近中性
# （90.545 / 0.14882 / 0.7423；91.393 / 0.13660 / 0.5767）。也就是说频带改写这条机制只在弱骨干
# 上兑现，而 FGR-Cross 在 R50·ZN 上已经拿到 92.166 / 0.12240 / 0.4988（比 FGR 本体高、HD 压到
# 0.4988）。因此 U-Net 是关键格：机制若真有效，这里应当比 R50 更明显；若在 U-Net 上反而不如
# FGR 本体，说明跨路分工依赖强骨干的语义低频，mechanism 与骨干绑定，这条结论对论文有用。
#
# 四臂 = {SPARC, Zhongnan} × {raw（直接分工）, diff（去公共成分）}，全部 --fgr 1 --fgr_pos dec
# --fgr_cross 1 [--fgr_cross_diff 1]，宿主 --arch unet --unet_style plain --unet_base 64。
# 参照（a0 / seed 42 / 100 ep）：基线 88.831 / 0.175 / 0.8494（SPARC）、90.470 / 0.154 / 0.7220（ZN）；
# FGR 本体 90.204 / 0.7619（SPARC）、91.747 / 0.12914 / 0.5416（ZN）。
# 判词：Dice ≥ +0.5 且 HD ≤ −0.1（对 a0 基线），并要求不劣于 FGR 本体。
#
# U-Net 单臂实测 112 min（SPARC）/ 140 min（ZN），四臂约 8.4 h。
# 排位：p=1（用户直接指派，最高）。
#
# 用法：powershell -ExecutionPolicy Bypass -File scripts\queue_fgr_cross_unet.ps1 -DryRun
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
Add-Type -Namespace Win32 -Name PowerFgrXU -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
"@
[Win32.PowerFgrXU]::SetThreadExecutionState([uint32]"0x80000000" -bor [uint32]1) | Out-Null

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 10

$statusPath = Join-Path $logDir "queue_fgr_cross_unet_status.csv"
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
      "--fgr", "1", "--fgr_pos", "dec", "--fgr_mode", "whole")
}

$jobs = @(
    @{ n = "1"; name = "UNet-SPARC-fgrx-raw";  args = (Common) + $unet + @("--subset", "SPARC") + @("--fgr_cross", "1") },
    @{ n = "2"; name = "UNet-ZN-fgrx-raw";     args = (Common) + $unet + @("--subset", "Zhongnan") + @("--fgr_cross", "1") },
    @{ n = "3"; name = "UNet-SPARC-fgrx-diff"; args = (Common) + $unet + @("--subset", "SPARC") + @("--fgr_cross", "1", "--fgr_cross_diff", "1") },
    @{ n = "4"; name = "UNet-ZN-fgrx-diff";    args = (Common) + $unet + @("--subset", "Zhongnan") + @("--fgr_cross", "1", "--fgr_cross_diff", "1") }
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
Write-Host "[fgr_cross_unet] queue finished"
