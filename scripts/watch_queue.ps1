# Watchdog for the GPU queue supervisor (2026-11-22).
# Runs as a scheduled task every few minutes (or self-loops with -Loop).
# It restarts the supervisor when the supervisor process is gone, or alive but its
# heartbeat is stale while no trainer is running. Restart always resumes from
# logs\queue\supervisor_state.json, so nothing is re-run from zero by hand.

param(
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [int]$StaleMinutes = 10,
    [switch]$Loop,
    [int]$LoopSeconds = 300
)

$ErrorActionPreference = 'Continue'
$logDir = Join-Path $Root 'logs\queue'
$stateFile = Join-Path $logDir 'supervisor_state.json'
$hbFile = Join-Path $logDir 'supervisor_heartbeat.txt'
$instLock = Join-Path $logDir 'supervisor.lock'
$wdLog = Join-Path $logDir 'watchdog.log'
$psExe = 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe'
$supScript = Join-Path $Root 'scripts\queue_gpu_supervisor.ps1'

function Log-Line {
    param([string]$m)
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" | Out-File -FilePath $wdLog -Append -Encoding UTF8
}

function Get-SupPid {
    if (-not (Test-Path -LiteralPath $instLock)) { return 0 }
    try { return [int]((Get-Content -LiteralPath $instLock -Raw).Trim().Split(' ')[0]) } catch { return 0 }
}

function Get-Trainers {
    @(Get-CimInstance Win32_Process -Filter "name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine -like '*train.py*' })
}

function Get-HeartbeatAge {
    if (-not (Test-Path -LiteralPath $hbFile)) { return 9999 }
    $hb = Get-Content -LiteralPath $hbFile -Raw
    $line = ($hb -split "`n" | Where-Object { $_ -like 'heartbeat=*' } | Select-Object -First 1)
    if (-not $line) { return 9999 }
    $ts = $line.Substring('heartbeat='.Length).Trim()
    return [math]::Round(((Get-Date) - [datetime]$ts).TotalMinutes, 1)
}

function Get-PendingCount {
    if (-not (Test-Path -LiteralPath $stateFile)) { return -1 }
    try {
        $st = Get-Content -LiteralPath $stateFile -Raw -Encoding UTF8 | ConvertFrom-Json
        return @($st.jobs | Where-Object { $_.status -eq 'queued' -or $_.status -eq 'running' }).Count
    } catch { return -1 }
}

function Start-Sup {
    param([string]$Manifest, [string]$Why)
    $ts = Get-Date -Format 'yyyyMMdd_HHmm'
    $out = Join-Path $logDir "supervisor_restart_$ts.log"
    $inner = '"{0}" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "{1}" -Manifest "{2}" -Root "{3}"' -f $psExe, $supScript, $Manifest, $Root
    $cmd = 'cmd.exe /c "{0} >> "{1}" 2>&1"' -f $inner, $out
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = $Root }
    Log-Line "RESTART ($Why): supervisor -> cmd PID $($r.ProcessId), log $out"
    return $r.ReturnValue
}

while ($true) {
    # ---- single-instance enforcement (2026-11-22)
    # A second supervisor can only be created by a race between this watchdog and a
    # manual launcher (seen: SYSTEM-owned PID 7124 next to user-owned 7188, each with a
    # different manifest -> they would both grab the GPU after the current job ends).
    # Whoever owns supervisor.lock is the only legitimate one; everything else dies here.
    $lockOwner = Get-SupPid
    $supProcs = @(Get-CimInstance Win32_Process -Filter "name='powershell.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine -like '*queue_gpu_supervisor.ps1*' })
    foreach ($sp in $supProcs) {
        if ($sp.ProcessId -ne $lockOwner) {
            try {
                Stop-Process -Id $sp.ProcessId -Force -ErrorAction Stop
                Log-Line "killed stray supervisor PID $($sp.ProcessId) (lock owner=$lockOwner)"
            } catch {
                Log-Line "failed to kill stray supervisor PID $($sp.ProcessId): $($_.Exception.Message)"
            }
        }
    }

    $supPid = Get-SupPid
    $supAlive = $supPid -gt 0 -and ($null -ne (Get-Process -Id $supPid -ErrorAction SilentlyContinue))
    $hbAge = Get-HeartbeatAge
    $trainers = Get-Trainers
    $pending = Get-PendingCount

    if (-not (Test-Path -LiteralPath $stateFile)) {
        Log-Line "no state file, nothing scheduled; idle"
    } elseif ($pending -eq 0) {
        Log-Line "all jobs finished (pending=0); watchdog idle"
        if (-not $Loop) { exit 0 }
    } else {
        $manifest = $null
        try {
            $manifest = (Get-Content -LiteralPath $stateFile -Raw -Encoding UTF8 | ConvertFrom-Json).supervisor.manifest
        } catch {}
        # state may store the manifest as a path relative to $Root; resolve it before testing,
        # otherwise the watchdog's own cwd decides and it silently refuses to restart (fixed 2026-11-30)
        if ($manifest -and -not [System.IO.Path]::IsPathRooted($manifest)) {
            $manifest = Join-Path $Root $manifest
        }
        if (-not $manifest -or -not (Test-Path -LiteralPath $manifest)) {
            Log-Line "state has pending=$pending but manifest path missing/invalid ($manifest); cannot restart"
        } elseif (-not $supAlive) {
            if ($supPid -gt 0) { Log-Line "supervisor PID $supPid is dead, lock is stale (pending=$pending)" }
            else { Log-Line "supervisor not running (pending=$pending)" }
            Start-Sup -Manifest $manifest -Why 'dead'
        } elseif ($hbAge -gt $StaleMinutes -and $trainers.Count -eq 0) {
            Log-Line "supervisor PID $supPid alive but heartbeat stale ${hbAge}min, no trainer; killing and restarting"
            Stop-Process -Id $supPid -Force -ErrorAction SilentlyContinue
            Start-Sleep -Seconds 3
            Remove-Item -LiteralPath $instLock -Force -ErrorAction SilentlyContinue
            Start-Sup -Manifest $manifest -Why 'stale heartbeat'
        } else {
            Log-Line "ok: supervisor PID $supPid, heartbeat ${hbAge}min, trainers=$($trainers.Count), pending=$pending"
        }
    }

    if (-not $Loop) { exit 0 }
    Start-Sleep -Seconds $LoopSeconds
}
