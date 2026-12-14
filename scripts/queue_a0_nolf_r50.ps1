# 2026-11-21 队列：解码器 WRDM「去掉低频 LL」（--dec_wrmm_nolf）在 R50+DecoderCup 宿主的两臂
#
# 为什么补这一条：WRDM 家族的 2×2 覆盖里，baseline / wrdmlap / wrmmlap(mlkm) 四格已由
#   queue_a0_wrmm.ps1（arm 1/4/7/10 基线，2/5/8/11 wrdmlap，3/6/9/12 wrmmlap）覆盖；
#   而 nolf（HWD 的 1x1 输入由 4C(LL+3HF) 改 3C，只摘 LL 系数；WRDM 两支不变）此前只有 queue_a0_nolf.ps1 的 U-Net 两格，
#   R50+DecoderCup 宿主 SPARC / Zhongnan 两格一直没排。本队列补这两格。
#
# 单变量：与本队列参照 A0-R50DC-SPARC-wrmmlap（queue_a0_wrmm arm 9）和
#   A0-R50DC-ZN-wrmmlap（arm 12）逐字相同，只多 --dec_wrmm_nolf 1。
# 参数（CPU 冒烟 Temp/smoke_dec_wrmm_nolf_r50.py 已验）：完整臂 25,568,178 → 本臂 25,481,906
#   （少 86,272 = 256²+128²+64²+16²，即 DecoderCup 四级 1×1 由 4C→C 改 3C→C）。
#
# 配方与锚点：--recipe a0 + lists_official + seed 42 + bs8/ga1 + 100 ep + best-val。
# 优先级 p=30：低于 queue_a0_nolf(31)、高于 queue_a0_matrix(29) ——
#   不抢在跑的训练；wrmm(32) 收口 → nolf U-Net 两臂(31) → 本队列两臂(30) → matrix(29)。
#
# 判定（跑前登记，单 seed 只作筛选）：对同格 A0 基线判 ΔDice >= +0.5 且 ΔHD <= -0.1 mm；
#   并对同协议 R50 的完整 wrmmlap 臂判「去掉低频 LL 是掉还是涨」。
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 30

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$statusPath = Join-Path $logDir "queue_r50dc_nolf_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}

$common = @("train.py", "--dataset", "Carotid",
            "--list_dir", "./lists/lists_official",
            "--recipe", "a0",
            "--seed", "42", "--batch_size", "8", "--grad_accum", "1",
            "--max_epochs", "100", "--eval_test_every", "0")
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

$r50    = @("--arch", "baseline", "--vit_layers", "0")
$dwrmm  = @("--dec_wrmm", "1", "--dec_wrmm_op", "lap", "--dec_wrmm_mlkm", "1", "--dec_wrmm_nolf", "1")

$jobs = @(
    @{ n = "1"; name = "A0-R50DC-SPARC-wrmmlap-nolf"; args = $common + $r50 + @("--subset", "SPARC")    + $dwrmm },
    @{ n = "2"; name = "A0-R50DC-ZN-wrmmlap-nolf";     args = $common + $r50 + @("--subset", "Zhongnan") + $dwrmm }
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
Write-Host "[a0_nolf_r50] queue finished"
