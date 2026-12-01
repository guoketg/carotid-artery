# 旧口径（SPARC U-Net 86% 那一代）下的 DDBE(lapf, 无低频) × RHD 矩阵（2026-11-26 用户指派）
#
# 「原来的口径」= 200 epoch / bs4+ga2 / 0.5CE+0.5Dice / SGD 0.01 / lists_Carotid2D（SPARC 350-160、
#   Zhongnan 448-187）/ seed 1234 / U-Net 用旧残差版 --unet_style res（60.30 M，基线 86.5455）。
#
# 结构项一律 lapf（全分辨率拉普拉斯，不做分解、不做转置卷积上采样，强制 nolf，**不含低频**）：
#   U-Net : --ddbe 4 --ddbe_hf_op lapf --ddbe_nolf 1
#   R50   : --bdfr_v2 1 --bdfr_wave_op lapf --bdfr_nolf 1
# 损失项按用户指定分档：UNet = RHD sym I6，ResNet = RHD sym I2。
#
# 现成、不重跑（同旧口径、同 seed 1234，可直接配对）：
#   基线 U-Net×SPARC 86.5455 / 0.22500 / HD 1.13618
#   基线 R50×SPARC   90.4903 / 0.14473 / HD 0.7062
#   RHD  U-Net×SPARC 88.2057 / 0.18150 / HD 0.88286（I6）
#   RHD  R50×SPARC   90.82   / 0.139   / HD 0.65    （I2）
#
# 本队列 10 臂 = {SPARC 四臂：DDBE、DDBE+RHD 各两宿主} + {Zhongnan 六臂：DDBE、RHD、DDBE+RHD 各两宿主}
#   （SPARC 的 RHD 单挂已有读数，故 SPARC 只有 4 臂；ZN 的 RHD 单挂两条缺格）。
#
# **单卡串行铁律**：任何时刻只允许一个 train.py 进程。每臂开跑前查 Get-TrainingProcess /
#   更高优先级队列、抢文件锁、再等 8 s 静默窗口，三重保证不会双开（2026-11-24 那次双进程抢卡
#   把单 epoch 从 33 s 拖到 80.5 s 的教训）。
#
# 用法：powershell -ExecutionPolicy Bypass -File scripts\queue_old_matrix_ddbe_rhd.ps1 -DryRun
#       （-Only 1,2 只跑指定臂；-NoZn 跳过后六臂，只把 SPARC 四臂跑完）
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [switch]$NoZn,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 6

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$statusPath = Join-Path $logDir "queue_old_matrix_ddbe_rhd_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}

$unetRes = @("--arch", "unet", "--unet_style", "res")
$r50     = @("--arch", "baseline", "--vit_layers", "0")
$ddbeU   = @("--ddbe", "4", "--ddbe_hf_op", "lapf", "--ddbe_nolf", "1")
$ddbeR   = @("--bdfr_v2", "1", "--bdfr_wave_op", "lapf", "--bdfr_nolf", "1")
$rhd6    = @("--loss", "rhd", "--rhd_term", "sym", "--rhd_w", "0.5", "--rhd_iters", "6")
$rhd2    = @("--loss", "rhd", "--rhd_term", "sym", "--rhd_w", "0.5", "--rhd_iters", "2")
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

function Common([string]$subset) {
    @("train.py", "--dataset", "Carotid",
      "--list_dir", "./lists/lists_Carotid2D",
      "--subset", $subset,
      "--seed", "1234", "--batch_size", "4", "--grad_accum", "2",
      "--max_epochs", "200", "--eval_test_every", "5")
}

$jobs = @(
    # ---- SPARC：DDBE × RHD 四臂（RHD 单挂两格已有旧口径读数）----
    @{ n = "1";  zn = $false; name = "OLD-PUNET-SPARC-ddbe4-lapf";           args = (Common "SPARC")    + $unetRes + $ddbeU },
    @{ n = "2";  zn = $false; name = "OLD-PUNET-SPARC-ddbe4-lapf-rhdI6";    args = (Common "SPARC")    + $unetRes + $ddbeU + $rhd6 },
    @{ n = "3";  zn = $false; name = "OLD-R50DC-SPARC-ddbe4-lapf";          args = (Common "SPARC")    + $r50 + $ddbeR },
    @{ n = "4";  zn = $false; name = "OLD-R50DC-SPARC-ddbe4-lapf-rhdI2";    args = (Common "SPARC")    + $r50 + $ddbeR + $rhd2 },
    # ---- Zhongnan：DDBE / RHD 单挂 / DDBE+RHD 六臂 ----
    @{ n = "5";  zn = $true;  name = "OLD-PUNET-ZN-rhdI6";                  args = (Common "Zhongnan") + $unetRes + $rhd6 },
    @{ n = "6";  zn = $true;  name = "OLD-PUNET-ZN-ddbe4-lapf";             args = (Common "Zhongnan") + $unetRes + $ddbeU },
    @{ n = "7";  zn = $true;  name = "OLD-PUNET-ZN-ddbe4-lapf-rhdI6";       args = (Common "Zhongnan") + $unetRes + $ddbeU + $rhd6 },
    @{ n = "8";  zn = $true;  name = "OLD-R50DC-ZN-rhdI2";                  args = (Common "Zhongnan") + $r50 + $rhd2 },
    @{ n = "9";  zn = $true;  name = "OLD-R50DC-ZN-ddbe4-lapf";             args = (Common "Zhongnan") + $r50 + $ddbeR },
    @{ n = "10"; zn = $true;  name = "OLD-R50DC-ZN-ddbe4-lapf-rhdI2";       args = (Common "Zhongnan") + $r50 + $ddbeR + $rhd2 }
)

foreach ($job in $jobs) {
    if ($NoZn -and $job.zn) { continue }
    if ($Only -and ($Only -split '[,;\s]+') -notcontains $job.n) { continue }
    while (-not $DryRun -and ((Get-TrainingProcess) -or (Get-OtherQueue))) {
        Write-Host "[$($job.name)] busy, waiting 60s... blocked by: $(Get-BlockReason)"
        Start-Sleep -Seconds 60
    }
    Write-Host "[$($job.name)] $Python $($job.args -join ' ')"
    if ($DryRun) { continue }

    $lock = Enter-LaunchLock
    # 第二道闸：锁拿到之后再等 8 s 静默窗口，堵「别人刚起 python、我恰好看到空卡」
    $quiet = $false
    for ($k = 0; $k -lt 12; $k++) {
        if (@(Get-TrainingProcess).Count -gt 0) { Start-Sleep -Seconds 5; continue }
        Start-Sleep -Seconds 1
        if (@(Get-TrainingProcess).Count -eq 0) { $quiet = $true; break }
    }
    if (-not $quiet) {
        Write-Host "[$($job.name)] gpu not quiet after lock, requeue"
        Exit-LaunchLock -LockPath $lock
        continue
    }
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
Write-Host "[old_matrix_ddbe_rhd] queue finished"
