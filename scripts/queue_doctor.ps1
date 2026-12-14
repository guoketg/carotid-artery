# Generic queue doctor (2026-12-09).
#
# Why this exists: every failure in the past month had a different cause
# (unregistered priority -> deadlock, hand-written wait -> deadlock, missing
# "train.py" in the arg list -> instant exit, $ErrorActionPreference=Stop ->
# queue dies on one stderr line). Each was fixed locally, and the next new
# failure still left the GPU idle for hours.
#
# This script is the single structural guard: if no registered queue process is
# alive while its arms are unfinished, relaunch that queue (queues themselves are
# resume-aware and skip arms already recorded as exit 0). Relaunches are
# rate-limited per queue, so a permanently broken arm cannot spin forever.
#
# Usage:
#   powershell -NoProfile -File scripts\queue_doctor.ps1            # loop forever
#   powershell -NoProfile -File scripts\queue_doctor.ps1 -Once      # one check
#
# Adding a new queue: add one row to $queues below (script/status/total).

param(
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$Once,
    [int]$PollSeconds = 120,
    [int]$MaxAttemptsPerQueue = 3,
    [int]$CooldownMinutes = 30
)

$ErrorActionPreference = "Continue"
$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logFile = Join-Path $logDir "queue_doctor.log"

function Write-DocLog {
    param([string]$Message)
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Message" | Out-File -FilePath $logFile -Append -Encoding utf8
}

# ---- single instance -------------------------------------------------------
$lockPath = Join-Path $logDir "queue_doctor.lock"
$gotLock = $false
try {
    $fs = [System.IO.File]::Open($lockPath, 'CreateNew', 'Write', 'None')
    $w = New-Object System.IO.StreamWriter($fs)
    $w.Write("$PID"); $w.Close()
    $gotLock = $true
} catch {
    $holder = $null
    try { $holder = (Get-Content -LiteralPath $lockPath -Raw).Trim() } catch { }
    if ($holder -match '^\d+$' -and (Get-Process -Id ([int]$holder) -ErrorAction SilentlyContinue)) {
        Write-Host "queue_doctor already running (PID $holder)"
        exit 0
    }
    Remove-Item -LiteralPath $lockPath -Force -ErrorAction SilentlyContinue
    $fs = [System.IO.File]::Open($lockPath, 'CreateNew', 'Write', 'None')
    $w = New-Object System.IO.StreamWriter($fs)
    $w.Write("$PID"); $w.Close()
    $gotLock = $true
}
if (-not $gotLock) { exit 1 }

# ---- registry -------------------------------------------------------------
# Order matters: the first pending entry is the one relaunched.
# watchdog = a dedicated watchdog script that already relaunches this queue;
# while that watchdog is alive the doctor stays out of its way.
$queues = @(
    @{ script = "queue_four_freq_a0_3seed.ps1"; status = "queue_four_freq_a0_3seed_status.csv"; total = 24; watchdog = "watch_four_freq.ps1" },
    @{ script = "queue_add3seed.ps1";           status = "queue_add3seed_status.csv";           total = 8;  watchdog = "" },
    @{ script = "queue_attr_a0_3sw.ps1";        status = "queue_attr_a0_3sw_status.csv";        total = 1;  watchdog = "" }
)

function Get-QueueProc {
    param([string]$Name)
    @(Get-CimInstance Win32_Process -Filter "name='powershell.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine -match [regex]::Escape($Name) })
}

function Get-Trainer {
    @(Get-CimInstance Win32_Process -Filter "name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine -like '*train.py*' })
}

function Get-DoneCount {
    param([string]$CsvName)
    $p = Join-Path $logDir $CsvName
    if (-not (Test-Path -LiteralPath $p)) { return 0 }
    try {
        return @(Import-Csv -Path $p |
            Where-Object { $_.job -and $_.exit_code -eq "0" } |
            Select-Object -ExpandProperty job -Unique).Count
    } catch { return 0 }
}

function Start-Queue {
    param([string]$ScriptName)
    $psExe = 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe'
    $ts = Get-Date -Format 'yyyyMMdd_HHmmss'
    $out = Join-Path $logDir ("doctor_relaunch_{0}_{1}.log" -f ($ScriptName -replace '\.ps1$', ''), $ts)
    $inner = '"{0}" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "{1}"' -f $psExe, (Join-Path $Root "scripts\$ScriptName")
    $cmd = 'cmd.exe /c "{0} >> "{1}" 2>&1"' -f $inner, $out
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = $Root }
    return @{ rc = $r.ReturnValue; pid = $r.ProcessId; log = $out }
}

$state = @{}
foreach ($q in $queues) {
    $state[$q.script] = @{ done = -1; attempts = 0; cooldown = [datetime]::MinValue }
}

Write-DocLog ("doctor started (pid={0}, poll={1}s, once={2})" -f $PID, $PollSeconds, [bool]$Once)

while ($true) {
    $trainers = @(Get-Trainer)
    $alive = @()
    foreach ($q in $queues) { $alive += Get-QueueProc $q.script }

    if ($alive.Count -gt 0) {
        Write-DocLog ("ok: queue alive pid={0}; trainers={1}" -f (($alive | ForEach-Object { $_.ProcessId }) -join ','), $trainers.Count)
        foreach ($q in $queues) { $state[$q.script].attempts = 0 }
    } else {
        $launched = $false
        foreach ($q in $queues) {
            $st = $state[$q.script]
            $done = Get-DoneCount $q.status
            if ($done -ge $q.total) { continue }
            if ((Get-Date) -lt $st.cooldown) { continue }
            if ($q.watchdog -and ((Get-QueueProc $q.watchdog).Count -gt 0)) {
                Write-DocLog ("skip: {0} pending ({1}/{2}) but watchdog {3} is alive" -f $q.script, $done, $q.total, $q.watchdog)
                continue
            }
            if ($st.done -eq $done) { $st.attempts++ } else { $st.attempts = 1; $st.done = $done }
            if ($st.attempts -gt $MaxAttemptsPerQueue) {
                $st.cooldown = (Get-Date).AddMinutes($CooldownMinutes)
                Write-DocLog ("FATAL: {0} relaunched {1}x without finishing a new arm ({2}/{3}); cooldown {4} min - check its job command" -f $q.script, $st.attempts, $done, $q.total, $CooldownMinutes)
                continue
            }
            $r = Start-Queue $q.script
            Write-DocLog ("RELAUNCH: {0} ({1}/{2} done, attempt {3}) rc={4} cmdPid={5} log={6}" -f $q.script, $done, $q.total, $st.attempts, $r.rc, $r.pid, $r.log)
            $st.done = $done
            $launched = $true
            break
        }
        if (-not $launched) {
            $pending = @($queues | Where-Object { (Get-DoneCount $_.status) -lt $_.total })
            if ($pending.Count -eq 0) {
                Write-DocLog "all registered queues finished; doctor exiting"
                Remove-Item -LiteralPath $lockPath -Force -ErrorAction SilentlyContinue
                exit 0
            }
        }
    }

    if ($Once) { break }
    Start-Sleep -Seconds $PollSeconds
}

Remove-Item -LiteralPath $lockPath -Force -ErrorAction SilentlyContinue
