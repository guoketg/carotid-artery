# FGR-Cross v3 首批六臂 · R50+DecoderCup 验证网格（2026-11-30 用户改网格为 ResNet）
#
# 宿主 = --arch baseline --vit_layers 0（ImageNet21k R50 编码器 + DecoderCup，解码器从零）。
# v3 = 替代式三源门控融合：w 通道谱门 × m 对齐空间门（W_s/W_x 投影后逐位置点积），
# [x, hf_skip, lf_ctx] 动态加权后 concat + 1×1 静态混合；默认直接替代、正常初始化。
# 六臂 = {SPARC, Zhongnan} × {rep-single（默认）, res-single（残差零核对照）, rep-agg（级联聚合）}。
# 参照（a0 / seed 42 / 100 ep，**R50+DecoderCup**，2026-11-30 更正：此前这两行误抄了 U-Net 基线）：
#   基线 SPARC 90.517 / 0.14392 / 0.68709、ZN 91.734 / 0.13038 / 0.55998；
#   FGR 本体 SPARC 90.545 / 0.14882 / 0.7423、ZN 91.393 / 0.13660 / 0.5767（均见 results.md §14）。
#   （88.831 / 0.175 / 0.8494 与 90.472 / 0.154 / 0.7223 是 **U-Net** 基线，不适用于本网格。）
# 旧「Cross」ZN 92.166 实为自娱 FGR：fgr_cross 标志设在 VisionTransformer 而前向读 decoder 自身属性，
#   且 FGRCross 缺 skip 通道投影；两处已于 2026-11-30 修复，旧四臂读数作废，见 results.md §16 勘误 2。
# 判词：Dice ≥ +0.5 且 HD ≤ −0.1（对 a0 基线），并要求不劣于 FGR 本体。
# 注意：R50 第 2 级 skip 通道 64≠x 128，v3 加一枚 64→128 proj_s（+8192）；agg 每级再加 C²/2 横向核。
# 冒烟：scripts\smoke_fgr_v3.py 17/17 PASS（2026-11-30，含 R50 DecoderCup 恒等/对齐/形状）。
#
# 用法：powershell -ExecutionPolicy Bypass -File scripts\queue_fgr_v3_r50.ps1 -DryRun
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
Add-Type -Namespace Win32 -Name PowerFgrV3R50 -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
"@
[Win32.PowerFgrV3R50]::SetThreadExecutionState([uint32]"0x80000000" -bor [uint32]1) | Out-Null

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 12

$statusPath = Join-Path $logDir "queue_fgr_v3_r50_status.csv"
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
      "--fgr", "1", "--fgr_pos", "dec", "--fgr_mode", "whole", "--fgr_v3", "1")
}

$jobs = @(
    @{ n = "1"; name = "R50DC-SPARC-v3-rep"; args = (Common) + $r50 + @("--subset", "SPARC") },
    @{ n = "2"; name = "R50DC-SPARC-v3-res"; args = (Common) + $r50 + @("--subset", "SPARC", "--fgr_residual", "1") },
    @{ n = "3"; name = "R50DC-SPARC-v3-agg"; args = (Common) + $r50 + @("--subset", "SPARC", "--fgr_ctx", "agg") },
    @{ n = "4"; name = "R50DC-ZN-v3-rep";     args = (Common) + $r50 + @("--subset", "Zhongnan") },
    @{ n = "5"; name = "R50DC-ZN-v3-res";     args = (Common) + $r50 + @("--subset", "Zhongnan", "--fgr_residual", "1") },
    @{ n = "6"; name = "R50DC-ZN-v3-agg";     args = (Common) + $r50 + @("--subset", "Zhongnan", "--fgr_ctx", "agg") }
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
Write-Host "[fgr_v3_r50] queue finished"