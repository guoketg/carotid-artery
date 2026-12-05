param(
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [string]$Manifest = "scripts\manifests\tailcvar_split_20261205.csv",
    [double]$MaxWaitHours = 24
)

$ErrorActionPreference = 'Continue'
$logDir = Join-Path $Root 'logs\queue'
if (-not (Test-Path -LiteralPath $logDir)) { New-Item -ItemType Directory -Force -Path $logDir | Out-Null }
$waitLog = Join-Path $logDir 'wait_tailcvar.log'
$supLog = Join-Path $logDir ('supervisor_tailcvar_' + (Get-Date -Format 'yyyyMMdd_HHmm') + '.log')

function W([string]$m) {
    $line = "$((Get-Date).ToString('yyyy-MM-dd HH:mm:ss')) $m"
    Add-Content -LiteralPath $waitLog -Value $line -Encoding UTF8
}

W "waiter start; target manifest=$Manifest"
$deadline = (Get-Date).AddHours($MaxWaitHours)
while ((Get-Date) -lt $deadline) {
    $sup = @(Get-CimInstance Win32_Process -Filter "name='powershell.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine -like '*queue_gpu_supervisor.ps1*' })
    if ($sup.Count -eq 0) { break }
    Start-Sleep -Seconds 30
}
$sup = @(Get-CimInstance Win32_Process -Filter "name='powershell.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -and $_.CommandLine -like '*queue_gpu_supervisor.ps1*' })
if ($sup.Count -gt 0) {
    W 'timeout waiting current supervisor; abort'
    exit 1
}

W 'current supervisor exited; launching tailcvar manifest'
$out = & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'scripts\start_queue_bg.ps1') `
    -Manifest $Manifest -Root $Root -LogFile $supLog *>&1
W ('launcher output: ' + ($out -join ' | '))
