# Watchdog for the four-method A0 queue.
# If the queue process disappears before all 24 arms finish, relaunch it once.
# The queue script itself now skips already-successful arms and continues after a failed arm,
# so an OOM on one method no longer stops the remaining methods.
param(
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [int]$PollSeconds = 60
)

$ErrorActionPreference = "Continue"
$queueScript = Join-Path $Root "scripts\queue_four_freq_a0_3seed.ps1"
$statusPath = Join-Path $Root "logs\queue\queue_four_freq_a0_3seed_status.csv"

function Get-FqQueueProc {
    Get-CimInstance Win32_Process -Filter "name='powershell.exe'" |
        Where-Object {
            $_.CommandLine -match 'queue_four_freq_a0_3seed\.ps1' -and
            $_.ProcessId -ne $PID
        }
}

function Get-DoneCount {
    if (-not (Test-Path $statusPath)) { return 0 }
    try {
        return @(Import-Csv -Path $statusPath |
            Where-Object { $_.exit_code -eq "0" } |
            Select-Object -ExpandProperty job -Unique).Count
    } catch { return 0 }
}

while (Get-FqQueueProc) {
    Write-Host "[watch] four-freq queue still alive, waiting ${PollSeconds}s..."
    Start-Sleep -Seconds $PollSeconds
}

$done = Get-DoneCount
if ($done -ge 24) {
    Write-Host "[watch] all 24 arms finished; no relaunch"
    exit 0
}

Write-Host "[watch] queue stopped with $done/24 arms done; relaunching with resume"
& "C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -ExecutionPolicy Bypass -File $queueScript
