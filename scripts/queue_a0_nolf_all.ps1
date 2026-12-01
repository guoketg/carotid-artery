# 2026-11-24 队列：低频一律去掉（用户定案）后的 12 臂
#
# 口径：本仓自 2026-11-24 起「放弃低频」——LL 近似子带不再进入任何模块。
#   ① WRDM(lap)+nolf 四臂：`--dec_wrmm 1 --dec_wrmm_op lap --dec_wrmm_nolf 1`，
#      不含 MLKM（用户已把 MLKM 从台账剔除），与 queue_a0_wrmm.ps1 的 wrdmlap 臂
#      逐字相同、只多 nolf。旧 `_dwrmm1_lap_mlkm_nolf` 四条读数含 MLKM，不作干净对照。
#   ② DDBE 去低频八臂：
#      v1（Plain U-Net 宿主）`--ddbe 4 --ddbe_hf_op lap --ddbe_nolf 1`
#         —— 删 LF 支（lf_in/lf_bn/lf_ca 不建，fuse 3C→2C），HF 仍拉普拉斯；
#      v2（R50+DecoderCup 宿主）`--bdfr_v2 1 --bdfr_wave_op lap --bdfr_nolf 1`
#         —— 删 Eq.4 的 LF 支，Eq.6 退化为 HF⊕CTX；
#      各 2 条（单挂 + RHD 组合，U-Net I6 / R50 I2），共 8 条。
#
# 对照：v1 对 `A0-PUNET-*-ddbe4-lap`、v2 对 `A0-R50DC-*-bdfr2_na_bwlap`（均含 LF）。
# 配方/评估：--recipe a0 + lists_official + seed 42 + bs8/ga1 + 100 ep + best-val。
# 优先级 p=30：与旧 nolf 队列(31)同段，高于 matrix(29)，低于 wrmm(32)。
#
# 参数量（CPU 冒烟 Temp/smoke_ddbe_nolf_20261124.py 实测，单块 C=64）：
#   DDBE v1 440,038 → 331,366（-108,672 = LF 104,576 + fuse 少一列 4,096）
#   DDBE v2 494,050 → 324,962（-169,088）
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
$statusPath = Join-Path $logDir "queue_a0_nolf_all_status.csv"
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
    # ① WRDM 换成「全分辨率拉普拉斯算子」（lapf）：不分解、不降采样、不插值回填，天然无低频
    @{ n = "1";  name = "A0-PUNET-SPARC-wrdmlapf";            args = $common + $unet + @("--subset", "SPARC",    "--dec_wrmm", "1", "--dec_wrmm_op", "lapf") },
    @{ n = "2";  name = "A0-PUNET-ZN-wrdmlapf";               args = $common + $unet + @("--subset", "Zhongnan", "--dec_wrmm", "1", "--dec_wrmm_op", "lapf") },
    @{ n = "3";  name = "A0-R50DC-SPARC-wrdmlapf";            args = $common + $r50  + @("--subset", "SPARC",    "--dec_wrmm", "1", "--dec_wrmm_op", "lapf") },
    @{ n = "4";  name = "A0-R50DC-ZN-wrdmlapf";               args = $common + $r50  + @("--subset", "Zhongnan", "--dec_wrmm", "1", "--dec_wrmm_op", "lapf") },
    # ② DDBE v1（Plain U-Net）× {SPARC, ZN} × {单挂, +RHD I6}：全分辨率 lap（lapf），无分解/无上采样
    @{ n = "5";  name = "A0-PUNET-SPARC-ddbe4-lapf";      args = $common + $unet + @("--subset", "SPARC",    "--ddbe", "4", "--ddbe_hf_op", "lapf", "--ddbe_nolf", "1") },
    @{ n = "6";  name = "A0-PUNET-ZN-ddbe4-lapf";         args = $common + $unet + @("--subset", "Zhongnan", "--ddbe", "4", "--ddbe_hf_op", "lapf", "--ddbe_nolf", "1") },
    @{ n = "7";  name = "A0-PUNET-SPARC-ddbe4-lapf-rhdI6"; args = $common + $unet + @("--subset", "SPARC",    "--ddbe", "4", "--ddbe_hf_op", "lapf", "--ddbe_nolf", "1") + (RhdArgs 6) },
    @{ n = "8";  name = "A0-PUNET-ZN-ddbe4-lapf-rhdI6";   args = $common + $unet + @("--subset", "Zhongnan", "--ddbe", "4", "--ddbe_hf_op", "lapf", "--ddbe_nolf", "1") + (RhdArgs 6) },
    # ③ DDBE v2（R50+DecoderCup）× {SPARC, ZN} × {单挂, +RHD I2}：Eq.3 换成全分辨率 lap，跳过转置卷积
    @{ n = "9";  name = "A0-R50DC-SPARC-bdfr2-lapf";      args = $common + $r50  + @("--subset", "SPARC",    "--bdfr_v2", "1", "--bdfr_wave_op", "lapf", "--bdfr_nolf", "1") },
    @{ n = "10"; name = "A0-R50DC-ZN-bdfr2-lapf";         args = $common + $r50  + @("--subset", "Zhongnan", "--bdfr_v2", "1", "--bdfr_wave_op", "lapf", "--bdfr_nolf", "1") },
    @{ n = "11"; name = "A0-R50DC-SPARC-bdfr2-lapf-rhdI2"; args = $common + $r50 + @("--subset", "SPARC",    "--bdfr_v2", "1", "--bdfr_wave_op", "lapf", "--bdfr_nolf", "1") + (RhdArgs 2) },
    @{ n = "12"; name = "A0-R50DC-ZN-bdfr2-lapf-rhdI2";   args = $common + $r50  + @("--subset", "Zhongnan", "--bdfr_v2", "1", "--bdfr_wave_op", "lapf", "--bdfr_nolf", "1") + (RhdArgs 2) }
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
Write-Host "[a0_nolf_all] queue finished"
