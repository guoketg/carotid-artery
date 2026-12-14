# One-shot status read-out for the GPU queue supervisor (2026-11-22).
# Answers "is anything actually running" in one call:
#   supervisor alive? heartbeat age? which job? why is it waiting? GPU state?

param(
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [int]$StaleMinutes = 5
)

$ErrorActionPreference = 'Continue'
$logDir = Join-Path $Root 'logs\queue'
$stateFile = Join-Path $logDir 'supervisor_state.json'
$hbFile = Join-Path $logDir 'supervisor_heartbeat.txt'
$instLock = Join-Path $logDir 'supervisor.lock'
$launchLock = Join-Path $env:TEMP 'carotid_gpu_launch.lock'

# ---- supervisor
$supPid = 0
if (Test-Path -LiteralPath $instLock) {
    try { $supPid = [int]((Get-Content -LiteralPath $instLock -Raw).Trim().Split(' ')[0]) } catch {}
}
$supAlive = $supPid -gt 0 -and ($null -ne (Get-Process -Id $supPid -ErrorAction SilentlyContinue))
"supervisor : " + $(if ($supAlive) { "alive (PID $supPid)" } elseif ($supPid -gt 0) { "DEAD (lock left by PID $supPid)" } else { 'not running' })

if (Test-Path -LiteralPath $stateFile) {
    try {
        $st = Get-Content -LiteralPath $stateFile -Raw -Encoding UTF8 | ConvertFrom-Json
        $age = [math]::Round(((Get-Date) - [datetime]$st.supervisor.heartbeat).TotalMinutes, 1)
        $flag = if ($age -gt $StaleMinutes) { 'STALE' } else { 'fresh' }
        "heartbeat  : $($st.supervisor.heartbeat) (${age} min ago, $flag)"
        "phase      : $($st.supervisor.phase) :: $($st.supervisor.note)"
        ''
        $st.jobs | Select-Object priority,status,name,minutes,exit_code,note |
            Format-Table -AutoSize | Out-String | Write-Host
    } catch { "state file unreadable: $_" }
} else { 'state file: none' }

# ---- live processes
$trainer = @(Get-CimInstance Win32_Process -Filter "name='python.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -and $_.CommandLine -like '*train.py*' })
if ($trainer.Count -gt 0) {
    foreach ($t in $trainer) {
        $short = $t.CommandLine -replace '^.*train\.py\s*', ''
        "trainer    : PID $($t.ProcessId) :: $($short.Substring(0, [Math]::Min(120, $short.Length)))"
    }
} else { 'trainer    : none' }

$legacy = @(Get-CimInstance Win32_Process -Filter "name='powershell.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -and $_.CommandLine -match 'queue_[^\s]*\.ps1' -and
                    $_.CommandLine -notlike '*queue_gpu_supervisor*' -and
                    $_.CommandLine -notlike '*queue_status*' })
"legacy q   : " + $(if ($legacy.Count -gt 0) { (($legacy | ForEach-Object { $_.ProcessId }) -join ',') } else { 'none' })
"launchlock : " + $(if (Test-Path -LiteralPath $launchLock) { 'present (may be stale if no trainer)' } else { 'free' })

# ---- gpu
& nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.free,memory.total --format=csv
