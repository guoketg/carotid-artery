# 2026-12-01: wait for the current split_loss supervisor to exit, then launch split+cons.
#
# Why a waiter:
#   - queue_gpu_supervisor.ps1 enforces a single instance (current PID 50804); a second
#     supervisor exits with code 3.
#   - Its manifest is read once at startup, so appended rows are not picked up.
# This script is started detached through WMI (parent = WmiPrvSE), polls the target PID,
# and calls start_queue_bg.ps1 as soon as the target is gone. queue_priority.ps1 is not used.
param(
    [int]$PidToWait = 50804,
    [string]$Root = "E:\mkl\code\python_code\carotid-artery"
)

$log = Join-Path $Root 'logs\queue\wait_split_cons_20261201.log'
function W([string]$m) {
    $line = "$((Get-Date).ToString('yyyy-MM-dd HH:mm:ss')) $m"
    Add-Content -LiteralPath $log -Value $line -Encoding UTF8
}

W "waiter start; target supervisor PID=$PidToWait"
$deadline = (Get-Date).AddHours(3)
while ((Get-Date) -lt $deadline) {
    if (-not (Get-Process -Id $PidToWait -ErrorAction SilentlyContinue)) { break }
    Start-Sleep -Seconds 30
}
if (Get-Process -Id $PidToWait -ErrorAction SilentlyContinue) {
    W 'timeout waiting target supervisor; abort'
    exit 1
}

W 'target supervisor exited; launching split_cons manifest'
$out = & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'scripts\start_queue_bg.ps1') `
    -Manifest (Join-Path $Root 'scripts\manifests\split_cons_20261201.csv') `
    -LogFile (Join-Path $Root 'logs\queue\supervisor_run_cons_20261201_1740.log') *>&1
W ('launcher output: ' + ($out -join ' | '))
