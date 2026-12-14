param(
    [string]$Manifest = "E:\mkl\code\python_code\carotid-artery\scripts\manifests\geo_20261203.csv"
)
$ErrorActionPreference = "Continue"
$root = "E:\mkl\code\python_code\carotid-artery"
$log = Join-Path $root "logs\queue\wait_then_launch_geo.log"
$status = Join-Path $root "logs\queue\supervisor_status.csv"

function Write-Log([string]$msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -LiteralPath $log -Value $line -Encoding UTF8
}

$coreJobs = @(
    'BURES-MEAN-R50-SPARC', 'BURES-COV-R50-SPARC',
    'BURES-W1.5-R50-SPARC', 'BURES-W6-R50-SPARC',
    'BURES-K512-R50-SPARC', 'BURES-NOSPLIT-R50-SPARC',
    'UNETPP-DS-SPARC', 'DEEPLAB-OS8-SPARC'
)

Write-Log "waiting for core queue (8 arms) to finish"
while ($true) {
    $rows = @(Import-Csv -LiteralPath $status -ErrorAction SilentlyContinue)
    $done = @($rows | Where-Object { $coreJobs -contains $_.job } |
        Select-Object -ExpandProperty job -Unique)
    if ($done.Count -ge $coreJobs.Count) {
        Write-Log ("core queue done: {0}/8" -f $done.Count)
        break
    }
    Start-Sleep -Seconds 60
}

$idle = 0
while ($idle -lt 300) {
    $sup = @(Get-CimInstance Win32_Process -Filter "name='powershell.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine -like '*queue_gpu_supervisor.ps1*' })
    $tr = @(Get-CimInstance Win32_Process -Filter "name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine -like '*train.py*' })
    if ($sup.Count -eq 0 -and $tr.Count -eq 0) {
        $idle += 60
    } else {
        $idle = 0
    }
    Start-Sleep -Seconds 60
}
Write-Log "GPU idle for 5 min, launching geometry queue (8 arms)"

for ($i = 0; $i -lt 10; $i++) {
    $out = & powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "scripts\start_queue_bg.ps1") -Manifest $Manifest 2>&1 | Out-String
    Write-Log ("launch try {0}: {1}" -f ($i + 1), ($out -replace "`r?`n", " | "))
    if ($out -match 'queue PID' -and $out -match 'heartbeat') {
        Write-Log "launch ok"
        break
    }
    Start-Sleep -Seconds 60
}
