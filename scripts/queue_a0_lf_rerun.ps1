# 2026-11-24 第二段队列：DDBE+lap「原口径」（保留 LF）重跑八臂
#
# 动机（用户 2026-11-24 指令）：先跑现口径（去低频），再把原口径同样重跑一遍，
# 两批在同一代码版本、同一 GPU/cuDNN 环境、同一 seed 下成对，读数只比绝对值。
# 注意这不是"重复历史"：历史上 11-21/11-22 落盘的 `_ddbe4_ddhflap` / `_bdfr2_na_bwlap`
# 仍在原目录、不动；本批用 `--tag lf` 另立快照目录，避免写进历史目录互相覆盖。
#
# 口径：--recipe a0 + lists_official + seed 42 + bs8/ga1 + 100 ep + best-val。
#   v1（Plain U-Net 宿主）`--ddbe 4 --ddbe_hf_op lap --ddbe_nolf 0 --tag lf`
#   v2（R50+DecoderCup）    `--bdfr_v2 1 --bdfr_wave_op lap --bdfr_nolf 0 --tag lf`
#   各 2 条（单挂 + RHD 组合，U-Net I6 / R50 I2），共 8 条。
#
# 排队：p=29，低于现口径队列 queue_a0_nolf_all.ps1(30)，后者不结束本队列不抢卡；
# 即执行顺序 = 现口径 12 臂 → 本队列原口径 8 臂。
#
# 判定：同格「现口径 vs 原口径」只看 Dice/ASSD/HD 绝对值（不列 Δ，见 results.md §14/§15）。
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 29

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$statusPath = Join-Path $logDir "queue_a0_lf_rerun_status.csv"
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

function RhdArgs([int]$iters) {
    @("--loss", "rhd", "--rhd_base", "bce_dice_sum",
      "--rhd_term", "sym", "--rhd_w", "0.5", "--rhd_iters", "$iters")
}

$jobs = @(
    # DDBE v1（Plain U-Net，保留 LF）× {SPARC, ZN} × {单挂, +RHD I6}
    @{ n = "1"; name = "A0-PUNET-SPARC-ddbe4-lap-lf";       args = $common + $unet + @("--subset", "SPARC",    "--ddbe", "4", "--ddbe_hf_op", "lap", "--ddbe_nolf", "0", "--tag", "lf") },
    @{ n = "2"; name = "A0-PUNET-ZN-ddbe4-lap-lf";          args = $common + $unet + @("--subset", "Zhongnan", "--ddbe", "4", "--ddbe_hf_op", "lap", "--ddbe_nolf", "0", "--tag", "lf") },
    @{ n = "3"; name = "A0-PUNET-SPARC-ddbe4-lap-lf-rhdI6"; args = $common + $unet + @("--subset", "SPARC",    "--ddbe", "4", "--ddbe_hf_op", "lap", "--ddbe_nolf", "0", "--tag", "lf") + (RhdArgs 6) },
    @{ n = "4"; name = "A0-PUNET-ZN-ddbe4-lap-lf-rhdI6";    args = $common + $unet + @("--subset", "Zhongnan", "--ddbe", "4", "--ddbe_hf_op", "lap", "--ddbe_nolf", "0", "--tag", "lf") + (RhdArgs 6) },
    # DDBE v2（R50+DecoderCup，保留 LF）× {SPARC, ZN} × {单挂, +RHD I2}
    @{ n = "5"; name = "A0-R50DC-SPARC-bdfr2-lap-lf";       args = $common + $r50  + @("--subset", "SPARC",    "--bdfr_v2", "1", "--bdfr_wave_op", "lap", "--bdfr_nolf", "0", "--tag", "lf") },
    @{ n = "6"; name = "A0-R50DC-ZN-bdfr2-lap-lf";          args = $common + $r50  + @("--subset", "Zhongnan", "--bdfr_v2", "1", "--bdfr_wave_op", "lap", "--bdfr_nolf", "0", "--tag", "lf") },
    @{ n = "7"; name = "A0-R50DC-SPARC-bdfr2-lap-lf-rhdI2"; args = $common + $r50  + @("--subset", "SPARC",    "--bdfr_v2", "1", "--bdfr_wave_op", "lap", "--bdfr_nolf", "0", "--tag", "lf") + (RhdArgs 2) },
    @{ n = "8"; name = "A0-R50DC-ZN-bdfr2-lap-lf-rhdI2";    args = $common + $r50  + @("--subset", "Zhongnan", "--bdfr_v2", "1", "--bdfr_wave_op", "lap", "--bdfr_nolf", "0", "--tag", "lf") + (RhdArgs 2) }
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
Write-Host "[a0_lf_rerun] queue finished"
