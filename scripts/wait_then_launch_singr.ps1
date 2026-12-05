param(
    [int]$PidToWait = 0,
    [string]$Manifest = "scripts\manifests\singr_a0_20261204.csv",
    [string]$LogFile = "",
    [string]$WaitLog = "",
    [double]$MaxWaitHours = 24,
    [string]$Root = "E:\mkl\code\python_code\carotid-artery"
)

$ErrorActionPreference = 'Continue'
if (-not $WaitLog) { $WaitLog = Join-Path $Root 'logs\queue\wait_singr.log' }
if (-not $LogFile) { $LogFile = Join-Path $Root ('logs\queue\supervisor_singr_' + (Get-Date -Format 'yyyyMMdd_HHmm') + '.log') }

function W([string]$m) {
    $line = "$((Get-Date).ToString('yyyy-MM-dd HH:mm:ss')) $m"
    Add-Content -LiteralPath $WaitLog -Value $line -Encoding UTF8
}

W "waiter start; target supervisor PID=$PidToWait manifest=$Manifest"
$deadline = (Get-Date).AddHours($MaxWaitHours)
while ((Get-Date) -lt $deadline) {
    if (-not (Get-Process -Id $PidToWait -ErrorAction SilentlyContinue)) { break }
    Start-Sleep -Seconds 30
}
if (Get-Process -Id $PidToWait -ErrorAction SilentlyContinue) {
    W 'timeout waiting target supervisor; abort'
    exit 1
}

W 'target supervisor exited; launching SiNGR manifest'
$out = & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'scripts\start_queue_bg.ps1') `
    -Manifest $Manifest -Root $Root -LogFile $LogFile *>&1
W ('launcher output: ' + ($out -join ' | '))
