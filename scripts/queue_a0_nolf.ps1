# 2026-11-21 队列：解码器 WRDM 丢掉低频 LL 的两分支臂（用户直接指派）
#
# 目的：现役 `A0-PUNET-*-wrmmlap` = 拉普拉斯高频 + Haar 低频 LL + MLKM 三个部件。
# 本队列把 HWD 输入里的 LL 系数摘掉（`--dec_wrmm_nolf 1`）：WRDM 仍是两支（HWD + 残差），只是 1×1 的输入由 4C 变 3C。
# 右支 3×3 stride1 残差卷积不动，再串 MLKM —— 即「高频细节 + 大核卷积」两分支。
#
# 单变量：与本队列的唯一参照 `A0-PUNET-SPARC-wrmmlap`（`queue_a0_wrmm.ps1` arm 3）
# 和 `A0-PUNET-ZN-wrmmlap`（同脚本 arm 6）逐字相同，只多 `--dec_wrmm_nolf 1`。
# 参数：完整臂 50,358,146 → 本臂 50,009,986（少 348,160 = 512²+256²+128²+64²，CPU 冒烟已验证）。
#
# 配方与锚点：--recipe a0 + lists_official + seed 42 + bs8/ga1 + 100 ep + best-val。
# 优先级 p=31：低于 queue_a0_wrmm(32)，高于 queue_a0_matrix(29) ——
# 不抢正在跑的训练，等 wrmm 12 臂收口后独占卡跑本队列两臂，matrix 顺延。
#
# 判定（跑前登记，单 seed 只作筛选）：对同格 A0 基线判 ΔDice >= +0.5 且 ΔHD <= -0.1 mm；
# 同时对完整 wrmmlap 臂判「去掉 LL 是掉还是涨」（Δ 只取同协议配对差）。
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 31

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$statusPath = Join-Path $logDir "queue_punet_nolf_status.csv"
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
$dwrmm = @("--dec_wrmm", "1", "--dec_wrmm_op", "lap", "--dec_wrmm_mlkm", "1", "--dec_wrmm_nolf", "1")

$jobs = @(
    @{ n = "1"; name = "A0-PUNET-SPARC-wrmmlap-nolf"; args = $common + $unet + @("--subset", "SPARC") + $dwrmm },
    @{ n = "2"; name = "A0-PUNET-ZN-wrmmlap-nolf";     args = $common + $unet + @("--subset", "Zhongnan") + $dwrmm }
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
Write-Host "[a0_nolf] queue finished"
