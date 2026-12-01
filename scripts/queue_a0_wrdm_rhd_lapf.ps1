# 2026-11-25 队列：WRDM(lapf，无低频) + RHD 联合四臂，补齐表4 的四格空白
#
# 口径（用户 2026-11-25 再次确认）：WRDM 不能有低频，频带支就是直接过一记全分辨率 Laplacian
#   —— 即 --dec_wrmm 1 --dec_wrmm_op lapf（networks/wavelet.py 的 laplacian_full_channels）。
#   这条路径不分解、不降采样、不插值回填，天然无低频；--dec_wrmm_nolf 在此为冗余开关，
#   train.py 明令禁止 lapf 与 nolf 同开，故此处不加 nolf。
#
# 为什么只跑四条：表4 = {SPARC, Zhongnan} × {Plain UNet, R50+DecoderCup} × {baseline, WRDM, RHD, WRDM+RHD}。
#   baseline 与 RHD 单挂与 WRDM 算子无关，取现成 a0 读数；WRDM(lapf) 单挂四条 2026-11-24 已落盘
#   （SPARC UNet 39.9 min、ZN UNet 51.1、SPARC R50 19.9、ZN R50 25.1）；缺的正好是 WRDM+RHD 这四格。
#   旧 queue_a0_wrdm_rhd.ps1 的四条是 lap（含低频）口径，不能顶替。
#
# 顺序：SPARC UNet → SPARC R50 → Zhongnan UNet → Zhongnan R50，逐个串行，单进程独占。
# 配方：--recipe a0 + lists_official + seed 42 + bs8/ga1 + 100 ep + best-val。
# RHD：--loss rhd --rhd_base bce_dice_sum --rhd_term sym --rhd_w 0.5，U-Net 侧 I6、R50 侧 I2。
# 优先级 p=3（排尾）：与 queue_c2d_edge_attrib.ps1 同级，靠 PID 全序排在其后，严禁两进程同卡并行。
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 3

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$statusPath = Join-Path $logDir "queue_a0_wrdm_rhd_lapf_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

function Set-BsGa([string[]]$a, [string]$bs, [string]$ga) {
    $out = @($a)
    for ($i = 0; $i -lt $out.Count - 1; $i++) {
        if ($out[$i] -eq "--batch_size") { $out[$i + 1] = $bs }
        elseif ($out[$i] -eq "--grad_accum") { $out[$i + 1] = $ga }
    }
    return , $out
}

$common = @("train.py", "--dataset", "Carotid",
            "--list_dir", "./lists/lists_official",
            "--recipe", "a0",
            "--seed", "42", "--batch_size", "8", "--grad_accum", "1",
            "--max_epochs", "100", "--eval_test_every", "0")
$unet  = @("--arch", "unet", "--unet_style", "plain", "--unet_base", "64")
$r50   = @("--arch", "baseline", "--vit_layers", "0")
$dwrdm = @("--dec_wrmm", "1", "--dec_wrmm_op", "lapf")

function RhdArgs([int]$iters) {
    @("--loss", "rhd", "--rhd_base", "bce_dice_sum",
      "--rhd_term", "sym", "--rhd_w", "0.5", "--rhd_iters", "$iters")
}

$jobs = @(
    @{ n = "1"; name = "A0-PUNET-SPARC-wrdmlapf-rhdI6"; args = $common + $unet + @("--subset", "SPARC")    + $dwrdm + (RhdArgs 6) },
    @{ n = "2"; name = "A0-R50DC-SPARC-wrdmlapf-rhdI2";  args = $common + $r50  + @("--subset", "SPARC")    + $dwrdm + (RhdArgs 2) },
    @{ n = "3"; name = "A0-PUNET-ZN-wrdmlapf-rhdI6";     args = $common + $unet + @("--subset", "Zhongnan") + $dwrdm + (RhdArgs 6) },
    @{ n = "4"; name = "A0-R50DC-ZN-wrdmlapf-rhdI2";     args = $common + $r50  + @("--subset", "Zhongnan") + $dwrdm + (RhdArgs 2) }
)

foreach ($job in $jobs) {
    if ($Only -and ($Only -split '[,;\s]+') -notcontains $job.n) { continue }
    while (-not $DryRun -and ((Get-TrainingProcess) -or (Get-OtherQueue))) {
        Write-Host "[$($job.name)] busy, waiting 60s... blocked by: $(Get-BlockReason)"
        Start-Sleep -Seconds 60
    }
    if (-not $DryRun) {
        while (-not (Wait-GpuQuiet -QuietSec 10)) {
            Write-Host "[$($job.name)] gpu not quiet (train.py reappeared), retry in 30s"
            Start-Sleep -Seconds 30
        }
    }
    Write-Host "[$($job.name)] $Python $($job.args -join ' ')"
    if ($DryRun) { continue }

    $lock = Enter-LaunchLock
    $safe = ($job.name -replace '-', '_').ToLower()
    $ts = Get-Date -Format "yyyyMMdd_HHmmss"
    $jobLog = Join-Path $logDir "${safe}_$ts.log"
    $start = Get-Date
    Push-Location $Root
    & $Python @($job.args) *> $jobLog
    $code = $LASTEXITCODE
    Pop-Location

    if ($code -ne 0 -and (Select-String -Path $jobLog -Pattern "out of memory" -Quiet)) {
        Write-Host "[$($job.name)] OOM, retry bs4+ga2"
        $retry = Set-BsGa $job.args "4" "2"
        $jobLog2 = Join-Path $logDir "${safe}_bs4_$ts.log"
        & $Python @retry *> $jobLog2
        $code = $LASTEXITCODE
        $jobLog = $jobLog2
        $safe = "${safe}@bs4"
    }

    $end = Get-Date
    Exit-LaunchLock -LockPath $lock
    $minutes = [math]::Round(($end - $start).TotalMinutes, 1)
    "$($safe),$start,$end,$minutes,$code,$jobLog" |
        Out-File -FilePath $statusPath -Append -Encoding utf8
    Write-Host "[$($job.name)] end exit=$code ${minutes}min"
}
Write-Host "[wrdm_rhd_lapf] queue finished"