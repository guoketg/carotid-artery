# Fill the only runs that are short of 3 seeds:
#   UNet++ (deep supervision): seeds 317 and 1029 on SPARC + Zhongnan  -> 4 jobs
#   R50 + FCCF (fgr_cross split) seed 42 on SPARC + Zhongnan           -> 2 jobs
# Same a0 protocol as the existing runs. Not registered in queue_priority (default p=1).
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
try { Set-QueuePriority 5 } catch {}

$statusPath = Join-Path $logDir "queue_fill3seed_status.csv"
if (-not (Test-Path $statusPath)) { "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8 }

$base = @("train.py", "--dataset", "Carotid", "--list_dir", "./lists/lists_official",
          "--recipe", "a0", "--img_size", "224", "--num_workers", "1",
          "--eval_test_every", "0", "--max_epochs", "100",
          "--batch_size", "8", "--grad_accum", "1")
$unetpp = @("--arch", "unetpp", "--unet_style", "plain", "--unet_base", "64", "--unetpp_ds", "1", "--tag", "repro_unetppds")
$fccf   = @("--arch", "baseline", "--vit_layers", "0", "--fgr", "1", "--fgr_pos", "dec", "--fgr_mode", "whole", "--fgr_cross", "1", "--fgr_band", "split", "--tag", "ms3_split")

$jobs = @(
    @{ name = "UNETPP-SPARC-s317"; args = $base + $unetpp + @("--subset", "SPARC",    "--seed", "317") },
    @{ name = "UNETPP-SPARC-s1029";args = $base + $unetpp + @("--subset", "SPARC",    "--seed", "1029") },
    @{ name = "UNETPP-ZN-s317";    args = $base + $unetpp + @("--subset", "Zhongnan", "--seed", "317") },
    @{ name = "UNETPP-ZN-s1029";   args = $base + $unetpp + @("--subset", "Zhongnan", "--seed", "1029") },
    @{ name = "FCCF-R50-SPARC-s42";args = $base + $fccf   + @("--subset", "SPARC",    "--seed", "42") },
    @{ name = "FCCF-R50-ZN-s42";   args = $base + $fccf   + @("--subset", "Zhongnan", "--seed", "42") }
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
Write-Host "[fill3seed] queue finished"
