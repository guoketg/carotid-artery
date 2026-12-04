param(
    [string]$Manifest = "E:\mkl\code\python_code\carotid-artery\scripts\manifests\sc_20261204.csv"
)
$root = "E:\mkl\code\python_code\carotid-artery"
$log = Join-Path $root "logs\queue\wait_then_launch_sc.log"

function Write-Log([string]$msg) {
    Add-Content -LiteralPath $log -Encoding UTF8 -Value ("[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg)
}

$idle = 0
while ($idle -lt 300) {
    $sup = @(Get-CimInstance Win32_Process -Filter "name='powershell.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine -like '*queue_gpu_supervisor.ps1*' })
    $tr = @(Get-CimInstance Win32_Process -Filter "name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine -like '*train.py*' })
    if ($sup.Count -eq 0 -and $tr.Count -eq 0) { $idle += 60 } else { $idle = 0 }
    Start-Sleep -Seconds 60
}
Write-Log "GPU idle 5 min, launching star-convex queue (2 arms)"

for ($i = 0; $i -lt 10; $i++) {
    $out = & powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "scripts\start_queue_bg.ps1") -Manifest $Manifest 2>&1 | Out-String
    Write-Log ("try {0}: {1}" -f ($i + 1), ($out -replace "`r?`n", " | "))
    if ($out -match 'queue PID' -and $out -match 'heartbeat') { Write-Log "ok"; break }
    Start-Sleep -Seconds 60
}
