param(
    [int]$WaitPid = 41156,
    [string]$Manifest = "E:\mkl\code\python_code\carotid-artery\scripts\manifests\otblv_max_verify_20261203.csv"
)
$ErrorActionPreference = "Continue"
$root = "E:\mkl\code\python_code\carotid-artery"
$log = Join-Path $root "logs\queue\wait_then_launch_otblv_verify.log"

function Write-Log([string]$msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -LiteralPath $log -Value $line -Encoding UTF8
}

Write-Log "waiter start, waiting supervisor PID $WaitPid"
while (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue) {
    Start-Sleep -Seconds 60
}
Write-Log "supervisor PID $WaitPid exited"
Start-Sleep -Seconds 45

# also make sure no trainer is left behind
for ($k = 0; $k -lt 20; $k++) {
    $tr = @(Get-CimInstance Win32_Process -Filter "name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine -like '*train.py*' })
    if ($tr.Count -eq 0) { break }
    Start-Sleep -Seconds 60
}

for ($i = 0; $i -lt 10; $i++) {
    $out = & powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "scripts\start_queue_bg.ps1") -Manifest $Manifest 2>&1 | Out-String
    Write-Log ("launch try {0}: {1}" -f ($i + 1), ($out -replace "`r?`n", " | "))
    if ($out -match 'queue PID' -and $out -match 'heartbeat') {
        Write-Log "launch ok"
        break
    }
    Start-Sleep -Seconds 60
}
