param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery"
)
$ErrorActionPreference = 'Continue'
Set-Location $Root

$manifest = Join-Path $Root 'scripts\manifests\fgrc_split_p0_20261201.csv'
$status = Join-Path $Root 'logs\queue\fgrc_split_p0_status.csv'
$logDir = Join-Path $Root 'logs\queue'
if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Force $logDir | Out-Null }
if (-not (Test-Path $status)) {
    'name,start,end,minutes,exit,log' | Set-Content -LiteralPath $status -Encoding UTF8
}

$rows = Import-Csv -LiteralPath $manifest
Write-Host "[fgrc-split-p0] jobs=$($rows.Count) waiting for current trainer/supervisor"

while ($true) {
    $busy = @(Get-CimInstance Win32_Process -Filter "name='python.exe'" |
              Where-Object { $_.CommandLine -match 'train\.py' })
    $sup = @(Get-CimInstance Win32_Process -Filter "name='powershell.exe'" |
             Where-Object { $_.CommandLine -match 'queue_gpu_supervisor' })
    if ($busy.Count -eq 0 -and $sup.Count -eq 0) { break }
    Start-Sleep -Seconds 60
}

foreach ($r in $rows) {
    $name = $r.name
    $argv = $r.args -split '\s+'
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $safe = $name.ToLower().Replace('-', '_')
    $log = Join-Path $logDir ("{0}_{1}.log" -f $safe, $stamp)
    $start = Get-Date
    Write-Host "[fgrc-split-p0] start $name"
    & $Python @argv *> $log
    $code = $LASTEXITCODE
    $end = Get-Date
    $mins = [math]::Round(($end - $start).TotalMinutes, 1)
    Add-Content -LiteralPath $status -Value ("{0},{1:o},{2:o},{3},{4},{5}" -f $name, $start, $end, $mins, $code, $log) -Encoding UTF8
    Write-Host "[fgrc-split-p0] done $name exit=$code min=$mins"
}
Write-Host "[fgrc-split-p0] all done"
