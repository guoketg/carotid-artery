# Single attribution arm (2026-12-09, user request).
#
# Backbone: STANDARD U-Net (--arch unet --unet_style plain --unet_base 64), NOT ResNet.
# Everything else follows the current A0 recipe: AdamW 1e-4 / wd 0.01 / cosine -> 1e-6 /
# clip 1.0, 100 epochs, a0 preprocessing, official split, seed 42. On top of that,
# stack exactly the three legacy switches:
#   loss    : bce_dice_sum (BCE + Dice, 1.0/1.0) -> ce_dice (0.5 CE + 0.5 Dice)
#   batch   : bs8 + accum 1                     -> bs4 + accum 2
#   select  : best-val                          -> last epoch (select_val 0)
#
# Reference: plain U-Net + AdamW + a0 at seed 42 (ATTR3_P_A) = 89.23 / 0.166 / 0.84,
# same 100 epochs, bs8, bce_dice_sum, best-val. Only the three switches differ.
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun
)

$ErrorActionPreference = "Continue"
Add-Type -Namespace Win32 -Name PowerAttrA0 -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
"@
[Win32.PowerAttrA0]::SetThreadExecutionState([uint32]"0x80000000" -bor [uint32]1) | Out-Null

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 7

$statusPath = Join-Path $logDir "queue_attr_a0_3sw_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}

$job = @{
    name = "ATTR-A0-3SW-PLAIN-SPARC"
    args = @(
        "train.py", "--dataset", "Carotid",
        "--list_dir", "./lists/lists_official", "--subset", "SPARC",
        "--seed", "42", "--img_size", "224", "--num_workers", "1",
        "--eval_test_every", "0",
        "--arch", "unet", "--unet_style", "plain", "--unet_base", "64",
        "--recipe", "a0", "--a0_prep", "1",
        "--max_epochs", "100",
        "--batch_size", "4", "--grad_accum", "2",
        "--loss", "ce_dice", "--select_val", "0",
        "--tag", "ATTR_A0_3SW_PLAIN"
    )
}
if ($job.args[0] -ne "train.py") { throw "job args must start with train.py (got '$($job.args[0])')" }
if (-not (Test-Path -LiteralPath $Python)) { throw "python not found: $Python" }

while (-not $DryRun -and ((Get-TrainingProcess) -or (Get-OtherQueue))) {
    Write-Host "[$($job.name)] busy, waiting 60s... blocked by: $(Get-BlockReason)"
    Start-Sleep -Seconds 60
}
Write-Host "[$($job.name)] $Python $($job.args -join ' ')"
if ($DryRun) { Write-Host "[attr_a0_3sw] dry run finished"; exit 0 }

$lock = Enter-LaunchLock
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
$jobLog = Join-Path $logDir "attr_a0_3sw_$ts.log"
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
Write-Host "[attr_a0_3sw] queue finished"
