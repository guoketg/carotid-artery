# B-DoU 损失单 seed 快速筛选（2026-12-09，用户指派「先做单 seed 快速验证」）
#
# 方法：Boundary Difference over Union Loss（Sun/Luo/Li, MICCAI 2023）
#   L = (G∪P − G∩P) / (G∪P − α·G∩P)，α = clamp(1 − 2C/S, 0, 1)
# 本项目接入口径：A0 基础项（BCE+Dice 各 1.0）+ w·B-DoU（--loss bdou --bdou_w 0.5）
#   —— 与同格 FGR-Cross split 基线只差一个 B-DoU 项（单变量）。
#
# 宿主（与 split 损失筛选/ABL 完全一致）：
#   --arch baseline --vit_layers 0 --fgr 1 --fgr_pos dec --fgr_mode whole
#   --fgr_cross 1 --fgr_band split --recipe a0 --seed 42 --bs8 ga1 --100ep
# 对照：同格 FGR-Cross split 单 seed R50/SPARC = 90.73 / 0.143 / 0.72
# 判定：ΔHD ≤ −0.1（mm）且 ΔDice ≥ −0.3 才算有增益；单 seed 只作筛选。
#
# 冒烟：scripts/smoke_bdou.py（CPU，六项全绿）先跑过再接卡。
# 排位：p=6，低于 attr_a0_3sw(p=7)/add3seed(p=8)/four_freq(p=9)，用户已登记队列先跑。
#
# 用法：powershell -ExecutionPolicy Bypass -File scripts\queue_bdou.ps1 -DryRun
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun
)

$ErrorActionPreference = "Continue"
Add-Type -Namespace Win32 -Name PowerBd -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
"@
[Win32.PowerBd]::SetThreadExecutionState([uint32]"0x80000000" -bor [uint32]1) | Out-Null

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 6

$statusPath = Join-Path $logDir "queue_bdou_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}

$common = @(
    "train.py", "--dataset", "Carotid", "--list_dir", "./lists/lists_official",
    "--recipe", "a0", "--seed", "42", "--batch_size", "8", "--grad_accum", "1",
    "--max_epochs", "100", "--eval_test_every", "0"
)
$fgr = @("--arch", "baseline", "--vit_layers", "0",
         "--fgr", "1", "--fgr_pos", "dec", "--fgr_mode", "whole",
         "--fgr_cross", "1", "--fgr_band", "split")

if ($common[0] -ne "train.py") { throw "作业参数必须以 train.py 开头（当前为 '$($common[0])'）" }
if (-not (Test-Path -LiteralPath $Python)) { throw "python 不存在：$Python" }

$jobs = @(
    @{ name = "BDOU-R50-FGRCSP-SPARC-s42";
       args = ($common + $fgr + @("--subset", "SPARC", "--loss", "bdou",
                "--bdou_w", "0.5", "--tag", "bdou_w0.5")) },
    @{ name = "SKELRECALL-R50-FGRCSP-SPARC-s42";
       args = ($common + $fgr + @("--subset", "SPARC", "--loss", "skelrecall",
                "--skelrecall_w", "0.5", "--skelrecall_tube", "2", "--tag", "skelrecall_w0.5")) }
)

foreach ($job in $jobs) {
    while (-not $DryRun -and ((Get-TrainingProcess) -or (Get-OtherQueue))) {
        Write-Host "[$($job.name)] busy, waiting 60s... blocked by: $(Get-BlockReason)"
        Start-Sleep -Seconds 60
    }
    Write-Host "[$($job.name)] $Python $($job.args -join ' ')"
    if ($DryRun) { continue }

    $lock = Enter-LaunchLock
    $ts = Get-Date -Format "yyyyMMdd_HHmmss"
    $slug = ($job.name.ToLower() -replace '[^a-z0-9]+', '_')
    $jobLog = Join-Path $logDir ("${slug}_$ts.log")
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
    if ($code -ne 0) { Write-Host "[stop] 非零退出，请看 $jobLog"; break }
}
Write-Host "[bdou] queue finished"
