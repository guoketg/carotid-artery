# A0 + lists_official：Boundary Loss 的三臂矩阵（2026-11-27 用户指派）
#
# 口径：--recipe a0（AdamW 1e-4 / wd 0.01 / cosine→1e-6 / clip 1.0 / bs8 ga1 / 100 ep /
#   lists_official / best-val / plain U-Net 28.95 M）。seed 42，与表 14-A/14-B 同格可配对。
#   基础项统一 bce_dice_sum（A0 基线），因此「基线 → +Boundary」是单变量；
#   `--bl_base bce_dice_sum` 为 2026-11-27 新增开关，冒烟 scripts/smoke_bl_base.py 已 4/4 通过。
#
# 三臂 × 四格 = 12 run（串行，约 5.2 h）：
#   1-4   Boundary 单挂            U-Net / R50 × SPARC / Zhongnan
#   5-8   Boundary + DDBE(lapf)    同上四格（R50 侧 = ResNet+DecoderCup，--bdfr_v2 1 + lapf + nolf）
#   9-12  Boundary + FGR           同上四格
#
# 对照（均已存在，不重跑）：
#   baseline 四格、FGR 四格（表 14-A）、DDBE lapf 四格（表 14-B），seed 42 同协议。
#   R50 三者同叠受 `--fgr` 与 `--bdfr_v2` 硬互斥限制，本队列不含。
#
# 用法：
#   powershell -ExecutionPolicy Bypass -File scripts\queue_a0_boundary_matrix.ps1 -DryRun
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 50

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$statusPath = Join-Path $logDir "queue_a0_boundary_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}

$unet  = @("--arch", "unet", "--unet_style", "plain", "--unet_base", "64")
$r50   = @("--arch", "baseline", "--vit_layers", "0")
$ddbeU = @("--ddbe", "4", "--ddbe_hf_op", "lapf", "--ddbe_nolf", "1")
$ddbeR = @("--bdfr_v2", "1", "--bdfr_wave_op", "lapf", "--bdfr_nolf", "1")
$fgr   = @("--fgr", "1")
$bl    = @("--loss", "boundary", "--bl_base", "bce_dice_sum", "--bl_w", "5.0")
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

function Common() {
    @("train.py", "--dataset", "Carotid",
      "--list_dir", "./lists/lists_official",
      "--recipe", "a0",
      "--seed", "42", "--batch_size", "8", "--grad_accum", "1",
      "--max_epochs", "100", "--eval_test_every", "0")
}

$jobs = @(
    @{ n = "1";  name = "A0-PUNET-SPARC-bl";          args = (Common) + $unet + @("--subset", "SPARC")    + $bl },
    @{ n = "2";  name = "A0-PUNET-ZN-bl";             args = (Common) + $unet + @("--subset", "Zhongnan") + $bl },
    @{ n = "3";  name = "A0-R50DC-SPARC-bl";          args = (Common) + $r50  + @("--subset", "SPARC")    + $bl },
    @{ n = "4";  name = "A0-R50DC-ZN-bl";             args = (Common) + $r50  + @("--subset", "Zhongnan") + $bl },
    @{ n = "5";  name = "A0-PUNET-SPARC-bl-ddbeLapF"; args = (Common) + $unet + @("--subset", "SPARC")    + $bl + $ddbeU },
    @{ n = "6";  name = "A0-PUNET-ZN-bl-ddbeLapF";    args = (Common) + $unet + @("--subset", "Zhongnan") + $bl + $ddbeU },
    @{ n = "7";  name = "A0-R50DC-SPARC-bl-ddbeLapF"; args = (Common) + $r50  + @("--subset", "SPARC")    + $bl + $ddbeR },
    @{ n = "8";  name = "A0-R50DC-ZN-bl-ddbeLapF";    args = (Common) + $r50  + @("--subset", "Zhongnan") + $bl + $ddbeR },
    @{ n = "9";  name = "A0-PUNET-SPARC-bl-fgr";      args = (Common) + $unet + @("--subset", "SPARC")    + $bl + $fgr },
    @{ n = "10"; name = "A0-PUNET-ZN-bl-fgr";         args = (Common) + $unet + @("--subset", "Zhongnan") + $bl + $fgr },
    @{ n = "11"; name = "A0-R50DC-SPARC-bl-fgr";      args = (Common) + $r50  + @("--subset", "SPARC")    + $bl + $fgr },
    @{ n = "12"; name = "A0-R50DC-ZN-bl-fgr";         args = (Common) + $r50  + @("--subset", "Zhongnan") + $bl + $fgr }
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
Write-Host "[a0_boundary_matrix] queue finished"
