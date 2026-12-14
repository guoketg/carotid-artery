# A0 3-seed reruns for the four frequency methods requested by user on 2026-12-07:
# FDFUNet, XNet, BDFR-Net, GobletNet x {SPARC,Zhongnan} x {42,317,1029} = 24 arms.
# Waits for the current training job and the Zhongnan classic-net queue, then runs.
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun
)

$ErrorActionPreference = "Continue"
Add-Type -Namespace Win32 -Name PowerFourFreq -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
"@
[Win32.PowerFourFreq]::SetThreadExecutionState([uint32]"0x80000000" -bor [uint32]1) | Out-Null

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 9

$statusPath = Join-Path $logDir "queue_four_freq_a0_3seed_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}
# Resume support: skip arms that already finished successfully (watchdog relaunch after an OOM/stop).
$done = @{}
try {
    Import-Csv -Path $statusPath | ForEach-Object {
        if ($_.job -and $_.exit_code -eq "0") { $done[$_.job] = $true }
    }
} catch {}

$common = @(
    "train.py", "--dataset", "Carotid",
    "--list_dir", "./lists/lists_official",
    "--recipe", "a0", "--img_size", "224", "--num_workers", "1",
    "--eval_test_every", "0", "--max_epochs", "100",
    "--batch_size", "8", "--grad_accum", "1"
)
$r50 = @("--arch", "baseline", "--vit_layers", "0")

$methods = @(
    @{ key = "bdfr";   name = "BDFR-Net";   tag = "fourfreq_bdfr";       args = $r50 + @("--bdfr_v2", "1") },
    @{ key = "fdf";    name = "FDFUNet";    tag = "fourfreq_fdf";        args = @("--arch", "fdfunet", "--fdfunet_variant", "full") },
    # XNet/Goblet 在 A0 bs8 下显存 11.9/12 GB，WDDM 抖动导致 4 h 只跑 27 epoch；
    # 改为等效 batch 8（bs2x4 / bs4x2），保证能在一晚内完成。
    @{ key = "xnet";   name = "XNet";       tag = "fourfreq_xnet_bs2";   args = @("--arch", "xnet", "--batch_size", "2", "--grad_accum", "4") },
    @{ key = "goblet"; name = "GobletNet";  tag = "fourfreq_goblet_bs4"; args = @("--arch", "gobletnet", "--hf_lambda", "0.3", "--batch_size", "4", "--grad_accum", "2") }
)

$jobs = @()
foreach ($m in $methods) {
    foreach ($subset in @("SPARC", "Zhongnan")) {
        foreach ($seed in @(42, 317, 1029)) {
            $jobs += @{
                name = ("FOURFREQ-A0-{0}-{1}-s{2}" -f $m.key.ToUpper(), $subset, $seed)
                args = $common + $m.args + @("--subset", $subset, "--seed", "$seed", "--tag", $m.tag)
            }
        }
    }
}

function Get-ReproZnQueue {
    Get-CimInstance Win32_Process -Filter "name='powershell.exe'" |
        Where-Object { $_.CommandLine -match 'queue_repro_zn\.ps1' } |
        Select-Object -First 1
}

foreach ($job in $jobs) {
    while (-not $DryRun -and ((Get-TrainingProcess) -or (Get-OtherQueue) -or (Get-ReproZnQueue))) {
        Write-Host "[$($job.name)] busy, waiting 60s... blocked by: $(Get-BlockReason)"
        Start-Sleep -Seconds 60
    }
    if ($done.ContainsKey($job.name)) {
        Write-Host "[$($job.name)] already done, skip"
        continue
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
    Write-Host "[$($job.name)] end exit=$code ${minutes}min log=$jobLog"
    if ($code -ne 0) {
        Write-Host "[fail] $($job.name) exit=$code; continue with next arm"
    }
}
Write-Host "[four_freq_a0_3seed] queue finished"
