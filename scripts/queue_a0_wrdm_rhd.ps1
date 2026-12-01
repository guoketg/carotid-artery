# 2026-11-21 队列：解码器 WRDM（只 WRDM 分支 + lap 算子，不带 MLKM）与 RHD 距离损失的联合臂
#
# 目的：回答「这个解码器模块与 RHD 是否有联合作用」。四臂 = {PlainUNet, R50+DecoderCup}
#   × {SPARC, Zhongnan}，全部 --dec_wrmm 1 --dec_wrmm_op lap（--dec_wrmm_mlkm 不开，即只走 WRDM 支）
#   + --loss rhd --rhd_base bce_dice_sum --rhd_term sym --rhd_w 0.5（U-Net 用 I6，R50 用 I2，
#   与 queue_a0_matrix 的分档一致）。
#
# 对照取现成读数，不重跑：
#   结构单臂 → queue_a0_wrmm 的 arm 2 / 5 / 8 / 11（同格 wrdmlap，同协议）
#   损失单臂 → queue_a0_matrix 的 job 2 / 10 / 6 / 14（同格 RHD，同协议）
#   基线     → queue_a0_wrmm 的 arm 1 / 4 / 7 / 10
#
# 配方与锚点：--recipe a0 + lists_official + seed 42 + bs8/ga1 + 100 ep + best-val。
# 优先级 p=31：低于 queue_a0_wrmm(32)、高于 queue_a0_matrix(29)。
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
$statusPath = Join-Path $logDir "queue_wrdm_rhd_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}

$common = @("train.py", "--dataset", "Carotid",
            "--list_dir", "./lists/lists_official",
            "--recipe", "a0",
            "--seed", "42", "--batch_size", "8", "--grad_accum", "1",
            "--max_epochs", "100", "--eval_test_every", "0")
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

$unet  = @("--arch", "unet", "--unet_style", "plain", "--unet_base", "64")
$r50   = @("--arch", "baseline", "--vit_layers", "0")
$dwrdm = @("--dec_wrmm", "1", "--dec_wrmm_op", "lap")

function RhdArgs([int]$iters) {
    @("--loss", "rhd", "--rhd_base", "bce_dice_sum",
      "--rhd_term", "sym", "--rhd_w", "0.5", "--rhd_iters", "$iters")
}

$jobs = @(
    @{ n = "1"; name = "A0-PUNET-SPARC-wrdmlap-rhdI6"; args = $common + $unet + @("--subset", "SPARC")    + $dwrdm + (RhdArgs 6) },
    @{ n = "2"; name = "A0-PUNET-ZN-wrdmlap-rhdI6";     args = $common + $unet + @("--subset", "Zhongnan") + $dwrdm + (RhdArgs 6) },
    @{ n = "3"; name = "A0-R50DC-SPARC-wrdmlap-rhdI2";  args = $common + $r50  + @("--subset", "SPARC")    + $dwrdm + (RhdArgs 2) },
    @{ n = "4"; name = "A0-R50DC-ZN-wrdmlap-rhdI2";     args = $common + $r50  + @("--subset", "Zhongnan") + $dwrdm + (RhdArgs 2) }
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
Write-Host "[a0_wrdm_rhd] queue finished"
