# 一次性补跑工具（2026-11-30）：等当前 supervisor 退出后，把指定 failed 臂改回 queued，
# 交给 watch_queue.ps1 的看门狗自动拉起（manifest 相对路径解析已于今日修复）。
# 只动 supervisor_state.json 里那一条 job 的状态字段，不碰任何 done 记录、不碰日志、不碰代码。
#
# 用法：
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\requeue_failed_arm.ps1 `
#       -ArmName R50DC-SPARC-v3-agg -SupervisorPid 34292
param(
    [Parameter(Mandatory = $true)][string]$ArmName,
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [int]$SupervisorPid = 0,
    [int]$PollSeconds = 60,
    [int]$MaxWaitMinutes = 240,
    [string]$Note = "requeued after fgr agg channel fix (2026-11-30)"
)

$ErrorActionPreference = 'Stop'
$logDir = Join-Path $Root 'logs\queue'
$stateFile = Join-Path $logDir 'supervisor_state.json'
$log = Join-Path $logDir 'requeue_failed_arm.log'

function Log-Line { param([string]$m)
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" | Out-File -FilePath $log -Append -Encoding UTF8
}

function Get-LockPid {
    $lf = Join-Path $logDir 'supervisor.lock'
    if (-not (Test-Path -LiteralPath $lf)) { return 0 }
    try { return [int]((Get-Content -LiteralPath $lf -Raw).Trim().Split(' ')[0]) } catch { return 0 }
}

function Test-SupervisorAlive {
    $pid0 = Get-LockPid
    $cands = @()
    if ($pid0 -gt 0) { $cands += $pid0 }
    if ($SupervisorPid -gt 0) { $cands += $SupervisorPid }
    foreach ($p in $cands) {
        if ($null -ne (Get-Process -Id $p -ErrorAction SilentlyContinue)) { return $true }
    }
    foreach ($sp in @(Get-CimInstance Win32_Process -Filter "name='powershell.exe'" -ErrorAction SilentlyContinue |
                      Where-Object { $_.CommandLine -and $_.CommandLine -like '*queue_gpu_supervisor.ps1*' })) {
        return $true
    }
    return $false
}

Log-Line "start: arm=$ArmName supervisorPid=$SupervisorPid maxwait=${MaxWaitMinutes}min"
$deadline = (Get-Date).AddMinutes($MaxWaitMinutes)
while ((Get-Date) -lt $deadline) {
    if (-not (Test-SupervisorAlive)) { break }
    Start-Sleep -Seconds $PollSeconds
}
if (Test-SupervisorAlive) {
    Log-Line "abort: supervisor still alive at deadline, arm=$ArmName untouched"
    exit 1
}
if (Test-Path -LiteralPath (Join-Path $logDir 'supervisor.lock')) {
    Remove-Item -LiteralPath (Join-Path $logDir 'supervisor.lock') -Force -ErrorAction SilentlyContinue
}

$st = Get-Content -LiteralPath $stateFile -Raw -Encoding UTF8 | ConvertFrom-Json
$job = @($st.jobs | Where-Object { $_.name -eq $ArmName }) | Select-Object -First 1
if (-not $job) { Log-Line "abort: job $ArmName not found"; exit 2 }
if ($job.status -ne 'failed') { Log-Line "no-op: $ArmName status=$($job.status)"; exit 0 }

$job.status = 'queued'
$job.tries = 0
$job.start = ''
$job.end = ''
$job.minutes = ''
$job.exit_code = ''
$job.log = ''
$job.note = $Note
$job.orphan_pid = 0

$tmp = "$stateFile.tmp"
$st | ConvertTo-Json -Depth 8 | Out-File -FilePath $tmp -Encoding UTF8
Move-Item -LiteralPath $tmp -Destination $stateFile -Force
$pending = @($st.jobs | Where-Object { $_.status -eq 'queued' -or $_.status -eq 'running' }).Count
Log-Line "requeued: $ArmName -> queued (pending=$pending); watchdog will resume the queue within 5 min"
