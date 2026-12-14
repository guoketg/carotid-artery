# GPU queue supervisor (2026-11-22): single consumer, manifest driven, crash survivable.
#
# Why this exists: the old design (N independent queue_*.ps1 each doing
#   while ((Get-TrainingProcess) -or (Get-OtherQueue)) { Start-Sleep 60 }
# ) can stall in four ways; see docs/queue-scheduler.md. This script replaces the
# N racing pollers with ONE owner that:
#   - reads its jobs from a manifest CSV (priority,name,args), no new ps1 per batch
#   - persists every job state to JSON (queued/running/done/failed) so a restart resumes
#   - writes a heartbeat every poll, so "alive but waiting" is distinguishable from "dead"
#   - gates on trainer process + legacy queue process + GPU free VRAM + stale launch lock
#   - keeps a human readable status CSV (job,start,end,minutes,exit_code,log)
#
# It is meant to be launched detached through scripts\start_queue_bg.ps1, never from a
# foreground terminal.

param(
    [string]$Manifest = "",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$StateFile = "",
    [int]$PollSeconds = 60,
    [int]$MaxRetries = 1,
    [int]$MinFreeVramMiB = 1500,
    [int]$MinFreeDiskGB = 15,
    [switch]$DryRun
)

$ErrorActionPreference = 'Continue'

# Keep Windows from idling into sleep while a job is in flight (ES_CONTINUOUS|ES_SYSTEM_REQUIRED).
try {
    Add-Type -Namespace CarotidWatch -Name Power -MemberDefinition @'
[DllImport("kernel32.dll", SetLastError = true)]
public static extern uint SetThreadExecutionState(uint esFlags);
'@ -ErrorAction Stop
    [CarotidWatch.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null   # 0x80000001
} catch { }
$ScriptName = 'queue_gpu_supervisor.ps1'
$LogDir = Join-Path $Root 'logs\queue'
if (-not (Test-Path -LiteralPath $LogDir)) { New-Item -ItemType Directory -Force -Path $LogDir | Out-Null }
if (-not $StateFile) { $StateFile = Join-Path $LogDir 'supervisor_state.json' }
$StatusCsv = Join-Path $LogDir 'supervisor_status.csv'
$HeartbeatFile = Join-Path $LogDir 'supervisor_heartbeat.txt'
$InstanceLock = Join-Path $LogDir 'supervisor.lock'
$LaunchLock = Join-Path $env:TEMP 'carotid_gpu_launch.lock'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'

function Write-Atomically {
    param([string]$Path, [string]$Text)
    $tmp = "$Path.tmp"
    Set-Content -LiteralPath $tmp -Value $Text -Encoding UTF8
    Move-Item -LiteralPath $tmp -Destination $Path -Force
}

function Get-GpuFreeMiB {
    try {
        $v = & nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null
        if ($v) { return [int](($v | Select-Object -First 1).ToString().Trim()) }
    } catch {}
    return $null
}

function Get-GpuUsedMiB {
    try {
        $v = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null
        if ($v) { return [int](($v | Select-Object -First 1).ToString().Trim()) }
    } catch {}
    return $null
}

function Get-Trainers {
    @(Get-CimInstance Win32_Process -Filter "name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine -like '*train.py*' })
}

function Get-LegacyQueues {
    @(Get-CimInstance Win32_Process -Filter "name='powershell.exe'" -ErrorAction SilentlyContinue |
        Where-Object {
            $_.ProcessId -ne $PID -and $_.CommandLine -and
            $_.CommandLine -match 'queue_[^\s]*\.ps1' -and
            $_.CommandLine -notlike "*$ScriptName*" -and
            $_.CommandLine -notlike '*queue_status*' -and
            $_.CommandLine -notlike '*queue_priority*' -and
            ($_.CommandLine -match '-File\s' -or $_.CommandLine -match '&\s')
        })
}

function Save-State {
    $json = $script:State | ConvertTo-Json -Depth 8
    Write-Atomically -Path $script:StateFile -Text $json
}

function Update-Heartbeat {
    param([string]$Phase, [string]$Note = "")
    $script:State.supervisor.heartbeat = (Get-Date).ToString('s')
    $script:State.supervisor.phase = $Phase
    $script:State.supervisor.note = $Note
    Save-State
    Set-Content -LiteralPath $HeartbeatFile -Encoding UTF8 -Value @(
        "pid=$PID",
        "phase=$Phase",
        "heartbeat=$($script:State.supervisor.heartbeat)",
        "note=$Note"
    )
}

function Get-Gate {
    # Returns $null when the GPU may be taken, otherwise a human readable reason.
    $tr = Get-Trainers
    if ($tr.Count -gt 0) {
        return ('trainer running: PID ' + (($tr | ForEach-Object { $_.ProcessId }) -join ','))
    }
    $lg = Get-LegacyQueues
    if ($lg.Count -gt 0) {
        return ('legacy queue alive: PID ' + (($lg | ForEach-Object { $_.ProcessId }) -join ','))
    }
    if (Test-Path -LiteralPath $LaunchLock) {
        # No trainer is running, so a held launch lock can only be a leftover.
        Remove-Item -LiteralPath $LaunchLock -Force -ErrorAction SilentlyContinue
        return 'stale launch lock cleared'
    }
    $free = Get-GpuFreeMiB
    if ($null -eq $free) { return 'nvidia-smi unavailable' }
    if ($free -lt $MinFreeVramMiB) { return "gpu free ${free} MiB < ${MinFreeVramMiB}" }
    try {
        $di = New-Object System.IO.DriveInfo((Split-Path -Qualifier $Root))
        $gb = [math]::Round($di.AvailableFreeSpace / 1GB, 1)
        if ($gb -lt $MinFreeDiskGB) { return "disk free ${gb} GB < ${MinFreeDiskGB} GB" }
    } catch {}
    return $null
}

function Test-OomInLog {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) { return $false }
    $hit = Select-String -LiteralPath $Path -Pattern 'CUDA out of memory|CUBLAS_STATUS_ALLOC_FAILED|OutOfMemoryError' -ErrorAction SilentlyContinue
    return ($hit -ne $null)
}

# ---------------------------------------------------------------- single instance
if (Test-Path -LiteralPath $InstanceLock) {
    $oldPid = 0
    try { $oldPid = [int]((Get-Content -LiteralPath $InstanceLock -Raw).Trim().Split(' ')[0]) } catch {}
    $alive = $oldPid -gt 0 -and (Get-Process -Id $oldPid -ErrorAction SilentlyContinue)
    if ($alive) {
        Write-Host "[supervisor] already running as PID $oldPid; refusing to start a second one"
        exit 3
    }
    Write-Host "[supervisor] clearing dead instance lock of PID $oldPid"
    Remove-Item -LiteralPath $InstanceLock -Force -ErrorAction SilentlyContinue
}
Set-Content -LiteralPath $InstanceLock -Encoding UTF8 -Value "$PID $((Get-Date).ToString('s'))"

# ---------------------------------------------------------------- manifest + state
if (-not $Manifest -or -not (Test-Path -LiteralPath $Manifest)) {
    Write-Host "[supervisor] manifest not found: $Manifest"
    Remove-Item -LiteralPath $InstanceLock -Force -ErrorAction SilentlyContinue
    exit 2
}
$rows = @(Import-Csv -LiteralPath $Manifest)
if ($rows.Count -eq 0) {
    Write-Host "[supervisor] manifest is empty: $Manifest"
    Remove-Item -LiteralPath $InstanceLock -Force -ErrorAction SilentlyContinue
    exit 2
}
$manifestName = Split-Path -Leaf $Manifest
$names = @($rows | ForEach-Object { $_.name })

# old state, keyed by job name
$oldJobs = @()
if (Test-Path -LiteralPath $StateFile) {
    try { $oldJobs = @((Get-Content -LiteralPath $StateFile -Raw -Encoding UTF8 | ConvertFrom-Json).jobs) } catch { $oldJobs = @() }
}

$stateJobs = @()
foreach ($r in $rows) {
    $prev = $oldJobs | Where-Object { $_.name -eq $r.name } | Select-Object -First 1
    $status = 'queued'; $tries = 0; $start = ''; $end = ''; $minutes = ''; $code = ''; $joblog = ''; $note = ''
    if ($prev) {
        $status = $prev.status; $tries = [int]$prev.tries
        $start = "$($prev.start)"; $end = "$($prev.end)"; $minutes = "$($prev.minutes)"
        $code = "$($prev.exit_code)"; $joblog = "$($prev.log)"; $note = "$($prev.note)"
        if ($status -eq 'running') {
            # A previous supervisor died mid-job. Keep the marker: the adoption pass below
            # either takes over the still-running trainer or requeues the job.
            $note = 'previous supervisor died mid-job'
        }
    }
    $stateJobs += [ordered]@{
        name = $r.name
        args = @($r.args -split '\s+' | Where-Object { $_ -ne '' })
        priority = [int]$r.priority
        status = $status
        tries = $tries
        start = $start
        end = $end
        minutes = $minutes
        exit_code = $code
        log = $joblog
        note = $note
        orphan_pid = 0
    }
}

$script:StateFile = $StateFile
$script:State = [ordered]@{
    supervisor = [ordered]@{
        pid = $PID
        started = (Get-Date).ToString('s')
        heartbeat = (Get-Date).ToString('s')
        phase = 'init'
        note = ''
        manifest = $Manifest
    }
    jobs = $stateJobs
}

if (-not (Test-Path -LiteralPath $StatusCsv)) {
    'job,start,end,minutes,exit_code,log' | Out-File -FilePath $StatusCsv -Encoding UTF8
}

Write-Host "[supervisor] pid=$PID manifest=$manifestName jobs=$($stateJobs.Count) python=$Python"
if ($DryRun) {
    foreach ($j in $script:State.jobs) {
        Write-Host ("[dry] p={0} {1} :: {2}" -f $j.priority, $j.name, ($j.args -join ' '))
    }
    Write-Host '[dry] no job launched'
    Remove-Item -LiteralPath $InstanceLock -Force -ErrorAction SilentlyContinue
    exit 0
}

# ---------------------------------------------------------------- adopt orphans
# If a previous supervisor died while a trainer was running, that trainer is still
# alive and is the only thing that survived. Take it over instead of re-running 100
# epochs: wait for its exit, then decide by the log (a finished run has a test summary).
$orphans = @($script:State.jobs | Where-Object { $_.status -eq 'running' })
if ($orphans.Count -gt 0) {
    $tr = Get-Trainers
    foreach ($o in $orphans) {
        $sig = (($o.args | Where-Object { $_ -ne 'train.py' }) -join ' ')
        $hit = $tr | Where-Object { $_.CommandLine -like "*$sig*" } | Select-Object -First 1
        if ($hit) {
            $o.orphan_pid = [int]$hit.ProcessId
            $o.note = "adopted orphan trainer PID $($hit.ProcessId)"
            Write-Host "[supervisor] adopt $($o.name) -> PID $($hit.ProcessId)"
        } else {
            $o.status = 'queued'
            $o.note = 'previous run interrupted, no orphan trainer found; requeued'
            Write-Host "[supervisor] requeue $($o.name)"
        }
    }
    Update-Heartbeat -Phase 'adopt' -Note ("{0} orphan job(s) checked" -f $orphans.Count)

    foreach ($o in @($script:State.jobs | Where-Object { $_.status -eq 'running' })) {
        $opid = [int]$o.orphan_pid
        while ($opid -gt 0 -and ($null -ne (Get-Process -Id $opid -ErrorAction SilentlyContinue))) {
            Update-Heartbeat -Phase 'running' -Note ("{0}: waiting adopted PID {1}" -f $o.name, $opid)
            Start-Sleep -Seconds 30
        }
        $hasSummary = $false
        if ($o.log -and (Test-Path -LiteralPath $o.log)) {
            $hasSummary = ($null -ne (Select-String -LiteralPath $o.log -Pattern 'test summary' -ErrorAction SilentlyContinue))
        }
        $o.end = (Get-Date).ToString('s')
        $o.exit_code = 'adopted'
        if ($hasSummary) {
            $o.status = 'done'
            $o.note = 'adopted; finished while supervisor was down'
        } else {
            $o.status = 'queued'
            $o.note = 'adopted; orphan ended without test summary, requeued'
        }
        "$($o.name),$($o.start),$($o.end),,$($o.exit_code),$($o.log)" |
            Out-File -FilePath $StatusCsv -Append -Encoding UTF8
        Write-Host "[supervisor] $($o.name) -> $($o.status) (adopted)"
    }
}

# ---------------------------------------------------------------- main loop
$pending = @($script:State.jobs | Where-Object { $_.status -ne 'done' })

while ($true) {
    $job = $script:State.jobs | Where-Object { $_.status -eq 'queued' } | Select-Object -First 1
    if (-not $job) { break }

    $reason = Get-Gate
    if ($reason) {
        Update-Heartbeat -Phase 'waiting' -Note ("{0}: {1}" -f $job.name, $reason)
        Write-Host "[supervisor] waiting ${PollSeconds}s for $($job.name) :: $reason"
        Start-Sleep -Seconds $PollSeconds
        continue
    }

    # ---- launch
    $ts = Get-Date -Format 'yyyyMMdd_HHmmss'
    $safe = ($job.name -replace '-', '_').ToLower()
    $jobLog = Join-Path $LogDir "${safe}_$ts.log"
    $lock = $null
    try {
        $lock = [System.IO.File]::Open($LaunchLock, 'CreateNew', 'Write', 'None')
        $lock.Close()
    } catch {
        $lock = 'blocked'
    }
    if ($lock -eq 'blocked') {
        Update-Heartbeat -Phase 'waiting' -Note ("{0}: launch lock busy" -f $job.name)
        Start-Sleep -Seconds 5
        continue
    }

    $job.status = 'running'; $job.start = (Get-Date).ToString('s'); $job.log = $jobLog
    $job.tries = [int]$job.tries + 1
    Update-Heartbeat -Phase 'running' -Note ("{0} (try {1})" -f $job.name, $job.tries)
    Write-Host "[supervisor] start $($job.name) (try $($job.tries)) -> $jobLog"

    $argStr = ($job.args | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' '
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = 'cmd.exe'
    $psi.WorkingDirectory = $Root
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.Arguments = '/c ""{0}" {1} > "{2}" 2>&1"' -f $Python, $argStr, $jobLog
    try {
        $proc = [System.Diagnostics.Process]::Start($psi)
    } catch {
        $proc = $null
    }
    if ($null -eq $proc) {
        $job.status = 'failed'; $job.note = 'failed to start process'
        Update-Heartbeat -Phase 'running' -Note ("{0}: start failed" -f $job.name)
        continue
    }

    # wait for it while keeping the heartbeat fresh (and report live progress)
    while (-not $proc.HasExited) {
        $prog = ''
        try {
            $tailLines = Get-Content -LiteralPath $jobLog -Tail 12 -ErrorAction SilentlyContinue
            foreach ($ln in $tailLines) {
                if ($ln -match 'epoch (\d+) val curve: dice=([0-9.]+)%') { $prog = "ep $($Matches[1]) val $($Matches[2])%" }
            }
            if (-not $prog) {
                foreach ($ln in $tailLines) { if ($ln -match 'iteration (\d+)') { $prog = "iter $($Matches[1])" } }
            }
        } catch { }
        if ($prog) {
            Update-Heartbeat -Phase 'running' -Note ("{0}: {1} (try {2})" -f $job.name, $prog, $job.tries)
        } else {
            Update-Heartbeat -Phase 'running' -Note ("{0} (try {1})" -f $job.name, $job.tries)
        }
        Start-Sleep -Seconds 30
    }
    $code = $proc.ExitCode
    $end = (Get-Date)
    $elapsed = [math]::Round(($end - [datetime]$job.start).TotalMinutes, 1)

    if (Test-Path -LiteralPath $LaunchLock) { Remove-Item -LiteralPath $LaunchLock -Force -ErrorAction SilentlyContinue }

    $job.end = $end.ToString('s'); $job.minutes = $elapsed; $job.exit_code = $code
    if ($code -eq 0) {
        $job.status = 'done'; $job.note = ''
        Write-Host "[supervisor] end $($job.name) exit=0 ${elapsed}min"
    } else {
        $oom = Test-OomInLog -Path $jobLog
        if ($oom) { $job.note = "exit=$code (CUDA OOM)" } else { $job.note = "exit=$code" }
        if ($job.tries -lt ($MaxRetries + 1)) {
            $job.status = 'queued'
            Write-Host "[supervisor] retry $($job.name) exit=$code oom=$oom (try $($job.tries)/$($MaxRetries + 1))"
        } else {
            $job.status = 'failed'
            Write-Host "[supervisor] FAILED $($job.name) exit=$code oom=$oom, see $jobLog"
        }
    }
    "$($job.name),$($job.start),$($job.end),$elapsed,$code,$jobLog" |
        Out-File -FilePath $StatusCsv -Append -Encoding UTF8
    Update-Heartbeat -Phase 'dispatch' -Note ("{0} exit={1}" -f $job.name, $code)
    Start-Sleep -Seconds 10
}

$done = @($script:State.jobs | Where-Object { $_.status -eq 'done' }).Count
$failed = @($script:State.jobs | Where-Object { $_.status -eq 'failed' }).Count
Update-Heartbeat -Phase 'done' -Note ("done=$done failed=$failed of $($script:State.jobs.Count)")
Write-Host "[supervisor] finished: done=$done failed=$failed"
try { [CarotidWatch.Power]::SetThreadExecutionState([uint32]2147483648) | Out-Null } catch { }
Remove-Item -LiteralPath $InstanceLock -Force -ErrorAction SilentlyContinue
exit 0
