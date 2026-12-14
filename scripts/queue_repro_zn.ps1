# Same-protocol Zhongnan runs for U-Net++ (deep supervision) and DeepLabv3+ (OS8).
# Unregistered queue => priority 1: waits for queue_attr_stack (p=3), runs before queue_unc_gate (p=0).
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun
)

$ErrorActionPreference = "Continue"
Add-Type -Namespace Win32 -Name PowerReproZN -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
"@
[Win32.PowerReproZN]::SetThreadExecutionState([uint32]"0x80000000" -bor [uint32]1) | Out-Null

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 2

$statusPath = Join-Path $logDir "queue_repro_zn_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}

$common = @(
    "train.py", "--dataset", "Carotid",
    "--list_dir", "./lists/lists_official", "--subset", "Zhongnan",
    "--recipe", "a0", "--seed", "42", "--img_size", "224", "--num_workers", "1",
    "--eval_test_every", "0", "--max_epochs", "100",
    "--batch_size", "8", "--grad_accum", "1"
)

$jobs = @(
    @{ name = "REPRO-UNETPP-ZN";
       args = $common + @("--arch", "unetpp", "--unet_style", "plain", "--unet_base", "64",
                          "--unetpp_ds", "1", "--tag", "repro_unetppds_zn") },
    @{ name = "REPRO-DEEPLABV3P-ZN";
       args = $common + @("--arch", "deeplabv3p", "--unet_style", "plain", "--unet_base", "64",
                          "--deeplab_os", "8", "--tag", "repro_deeplabv3pos8_zn") }
)

foreach ($job in $jobs) {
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
    Write-Host "[$($job.name)] end exit=$code ${minutes}min log=$jobLog"
    if ($code -ne 0) { Write-Host "[stop] $($job.name) non-zero exit"; break }
}
Write-Host "[repro_zn] queue finished"
