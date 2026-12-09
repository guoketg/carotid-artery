# Fill U-Net backbone FCCF (split) seed 42: SPARC + Zhongnan (2 runs).
# Same command as the existing 317/1029 `punet_ms3_splitunet` runs
# (see scripts/manifests/bures_split_3seed_20261204.csv).
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun
)
$ErrorActionPreference = "Continue"
$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
. (Join-Path $PSScriptRoot "queue_priority.ps1")
try { Set-QueuePriority 4 } catch {}

$statusPath = Join-Path $logDir "queue_fill3seed_extra_status.csv"
if (-not (Test-Path $statusPath)) { "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8 }

$base = @("train.py", "--dataset", "Carotid", "--list_dir", "./lists/lists_official",
          "--recipe", "a0", "--img_size", "224", "--num_workers", "1",
          "--eval_test_every", "0", "--max_epochs", "100", "--batch_size", "8", "--grad_accum", "1",
          "--arch", "unet", "--unet_style", "plain", "--unet_base", "64",
          "--fgr", "1", "--fgr_pos", "dec", "--fgr_mode", "whole", "--fgr_cross", "1", "--fgr_band", "split")

$jobs = @(
    @{ name = "FCCF-UNET-SPARC-s42"; args = $base + @("--subset", "SPARC",    "--seed", "42", "--tag", "ms3_splitunet") },
    @{ name = "FCCF-UNET-ZN-s42";    args = $base + @("--subset", "Zhongnan", "--seed", "42", "--tag", "ms3_splitunetzn") }
)

foreach ($job in $jobs) {
    while (-not $DryRun -and (Get-TrainingProcess)) {
        Write-Host "[$($job.name)] busy, waiting 60s... blocked by: $(Get-BlockReason)"; Start-Sleep -Seconds 60
    }
    Write-Host "[$($job.name)] $Python $($job.args -join ' ')"
    if ($DryRun) { continue }
    $lock = Enter-LaunchLock
    $ts = Get-Date -Format "yyyyMMdd_HHmmss"
    $jobLog = Join-Path $logDir (($job.name -replace '-','_').ToLower() + "_$ts.log")
    Start-Sleep -Seconds 5
    $start = Get-Date
    Push-Location $Root
    & $Python @($job.args) *> $jobLog
    $code = $LASTEXITCODE
    Pop-Location
    $end = Get-Date
    Exit-LaunchLock -LockPath $lock
    "$($job.name),$start,$end,$([math]::Round(($end-$start).TotalMinutes,1)),$code,$jobLog" | Out-File -FilePath $statusPath -Append -Encoding utf8
    Write-Host "[$($job.name)] end exit=$code log=$jobLog"
    if ($code -ne 0) { Write-Host "[stop] $($job.name) non-zero exit"; break }
}
Write-Host "[fill3seed-extra] queue finished"
