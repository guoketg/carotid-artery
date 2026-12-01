# FGR-Cross 四臂（2026-11-28 用户指派：把 skip 的高频细节与上采样支的语义低频分工后回注）
#
# 为什么是这个改法，而不是再挂一个模块：
#   历史读数（results.md §5(10)/§7(5)）已经否掉三条近似路线——
#     ABF（u_L−s_L / s_H−u_H 的纯残差搬运）90.5272/0.14556/0.42554，对基线 +0.037 判噪；
#     FGRSkip（只改送进解码器的 skip 副本）87.76/0.196/1.00，比主链位置低 0.5~0.9；
#     EFF（编码器侧跨尺度，lf 取更深一级）87.48/0.196/1.01，比同位置 FGR 低 1.14。
#   共同教训：① 改写必须落在主链上；② 两路内容不能直接拼（共线成分重复计权）。
#   FGR-Cross 因此只换 FGR 的频带来源（hf 取 skip、lf 取上采样支），保留 DCT 谱门与
#   零初始化 fuse，并给一个差分档（只搬运两路各自的独有成分），参数与 FGR 逐位相同。
#
# 四臂 = {SPARC, Zhongnan} × {raw（直接分工）, diff（去公共成分）}，
# 口径 --recipe a0 / R50+DecoderCup(--arch baseline --vit_layers 0) / seed 42 / 100 ep。
# 参照：A0 基线 90.517/0.14392/0.6871（SPARC）、91.734/0.13038/0.5600（ZN）；
#       FGR(dec) 90.545/0.14882/0.7423（SPARC）、91.393/0.13660/0.5767（ZN）。
# 判词：Dice ≥ +0.5 且 HD ≤ −0.1（对 A0 基线）；同时要求不劣于 FGR(dec)，否则说明分工没换来东西。
#
# 排位：p=20，排在 RHD v3（p=52）之后接卡。
#
# 用法：powershell -ExecutionPolicy Bypass -File scripts\queue_fgr_cross.ps1 -DryRun
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
Add-Type -Namespace Win32 -Name PowerFgrX -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
"@
[Win32.PowerFgrX]::SetThreadExecutionState([uint32]"0x80000000" -bor [uint32]1) | Out-Null

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 20

$statusPath = Join-Path $logDir "queue_fgr_cross_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}

$r50 = @("--arch", "baseline", "--vit_layers", "0")
function Common() {
    @("train.py", "--dataset", "Carotid",
      "--list_dir", "./lists/lists_official",
      "--recipe", "a0",
      "--seed", "42", "--batch_size", "8", "--grad_accum", "1",
      "--max_epochs", "100", "--eval_test_every", "0",
      "--fgr", "1", "--fgr_pos", "dec", "--fgr_mode", "whole")
}

$jobs = @(
    @{ n = "1"; name = "R50DC-SPARC-fgrx-raw";  args = (Common) + $r50 + @("--subset", "SPARC") + @("--fgr_cross", "1") },
    @{ n = "2"; name = "R50DC-ZN-fgrx-raw";     args = (Common) + $r50 + @("--subset", "Zhongnan") + @("--fgr_cross", "1") },
    @{ n = "3"; name = "R50DC-SPARC-fgrx-diff"; args = (Common) + $r50 + @("--subset", "SPARC") + @("--fgr_cross", "1", "--fgr_cross_diff", "1") },
    @{ n = "4"; name = "R50DC-ZN-fgrx-diff";    args = (Common) + $r50 + @("--subset", "Zhongnan") + @("--fgr_cross", "1", "--fgr_cross_diff", "1") }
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
Write-Host "[fgr_cross] queue finished"
