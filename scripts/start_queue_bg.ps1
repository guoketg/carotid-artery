# Detached launcher for long training queues (2026-11-22).
#
# The failure this prevents: a queue script started in a foreground terminal dies with
# that terminal; being only a polling waiter it leaves no trace and never resumes.
# Here the process is created by WMI (parent = WmiPrvSE, not your session), stdout goes
# to a file, and the launcher verifies the kitchen is actually on before returning.
#
# Usage:
#   .\start_queue_bg.ps1 -Manifest ..\scripts\manifests\a0_remaining_20261122.csv
#   .\start_queue_bg.ps1 -QueueScript ..\scripts\queue_a0_fgr_rhd.ps1

param(
    [string]$Manifest = "",
    [string]$QueueScript = "",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [string]$LogFile = "",
    [int]$VerifySeconds = 25
)

$ErrorActionPreference = 'Continue'
$psExe = 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe'   # 5.1: legacy mutual exclusion only sees powershell.exe
$logDir = Join-Path $Root 'logs\queue'
$ts = Get-Date -Format 'yyyyMMdd_HHmm'

if ($Manifest) {
    $scriptPath = Join-Path $Root 'scripts\queue_gpu_supervisor.ps1'
    $inner = '"{0}" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "{1}" -Manifest "{2}" -Root "{3}"' -f $psExe, $scriptPath, $Manifest, $Root
    if (-not $LogFile) { $LogFile = Join-Path $logDir "supervisor_run_$ts.log" }
    $label = "supervisor:$([System.IO.Path]::GetFileNameWithoutExtension($Manifest))"
} elseif ($QueueScript) {
    $scriptPath = $QueueScript
    if (-not [System.IO.Path]::IsPathRooted($scriptPath)) { $scriptPath = Join-Path $Root "scripts\$QueueScript" }
    $inner = '"{0}" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "{1}"' -f $psExe, $scriptPath
    if (-not $LogFile) { $LogFile = Join-Path $logDir "queue_run_$ts.log" }
    $label = "queue:$([System.IO.Path]::GetFileNameWithoutExtension($scriptPath))"
} else {
    Write-Host 'need -Manifest or -QueueScript'
    exit 2
}

if (-not (Test-Path -LiteralPath $scriptPath)) { Write-Host "script not found: $scriptPath"; exit 2 }
if (-not (Test-Path -LiteralPath $logDir)) { New-Item -ItemType Directory -Force -Path $logDir | Out-Null }

$cmd = 'cmd.exe /c "{0} >> "{1}" 2>&1"' -f $inner, $LogFile
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = $Root }
if ($r.ReturnValue -ne 0) { Write-Host "spawn failed rc=$($r.ReturnValue)"; exit 1 }
Write-Host "[launch] $label -> cmd PID $($r.ProcessId), log $LogFile"

Start-Sleep -Seconds $VerifySeconds

# ---- verification: the four signals that must all be true
$proc = @(Get-CimInstance Win32_Process -Filter "name='powershell.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -and $_.CommandLine -like "*$([System.IO.Path]::GetFileName($scriptPath))*" })
$trainer = @(Get-CimInstance Win32_Process -Filter "name='python.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -and $_.CommandLine -like '*train.py*' })
$gpuUsed = (& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
$hb = Join-Path $logDir 'supervisor_heartbeat.txt'

$ok = $true
if ($proc.Count -eq 0) { Write-Host '[verify] FAIL: queue process is gone'; $ok = $false }
else { Write-Host "[verify] ok: queue PID $($proc | ForEach-Object { $_.ProcessId }) alive" }
if ($Manifest) {
    if (Test-Path -LiteralPath $hb) {
        Write-Host "[verify] heartbeat: $((Get-Content -LiteralPath $hb -Raw).Trim() -replace "`r?`n", ' | ')"
    } else { Write-Host '[verify] FAIL: no heartbeat file'; $ok = $false }
}
Write-Host "[verify] trainer PID: $(if ($trainer.Count -gt 0) { $trainer.ProcessId -join ',' } else { 'none yet (waiting for gate)' })"
Write-Host "[verify] gpu used: $gpuUsed MiB"

if (-not $ok) {
    Write-Host "[verify] log tail:"
    if (Test-Path -LiteralPath $LogFile) { Get-Content -LiteralPath $LogFile -Tail 15 }
    exit 1
}
exit 0
