# 排队接力器（2026-11-30 23:00）：等当前 supervisor（v3 尾臂 + SPARC-agg 补跑）清空后，
# 用新 manifest 启动下一批，避免两代队列抢卡或抢 instance lock。
#
# 判定条件：instance lock 持有者已退出、无 queue_gpu_supervisor.ps1 进程、GPU 空闲显存够。
# 启动后若 supervisor 因锁被占立刻退出（exit 3），继续下一轮重试。
param(
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [string]$Manifest = "E:\mkl\code\python_code\carotid-artery\scripts\manifests\rhd64_sched_fgrx_20261130.csv",
    [int]$PollSeconds = 15,
    [int]$MaxWaitMinutes = 300,
    [int]$MinFreeVramMiB = 3000
)

$ErrorActionPreference = 'Continue'
$logDir = Join-Path $Root 'logs\queue'
$log = Join-Path $logDir 'rhd64_launch.log'
$sup = Join-Path $Root 'scripts\queue_gpu_supervisor.ps1'
$ps = 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe'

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
    if ($pid0 -gt 0 -and (Get-Process -Id $pid0 -ErrorAction SilentlyContinue)) { return $true }
    foreach ($sp in @(Get-CimInstance Win32_Process -Filter "name='powershell.exe'" -ErrorAction SilentlyContinue |
                      Where-Object { $_.CommandLine -and $_.CommandLine -like '*queue_gpu_supervisor.ps1*' })) {
        return $true
    }
    return $false
}

function Get-FreeVramMiB {
    try {
        $out = & nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null
        return [int](@($out)[0].Trim())
    } catch { return 0 }
}

Log-Line "start: manifest=$(Split-Path -Leaf $Manifest) maxwait=${MaxWaitMinutes}min"
$deadline = (Get-Date).AddMinutes($MaxWaitMinutes)
while ((Get-Date) -lt $deadline) {
    if (Test-SupervisorAlive) { Start-Sleep -Seconds $PollSeconds; continue }
    $free = Get-FreeVramMiB
    if ($free -lt $MinFreeVramMiB) {
        Log-Line "waiting: supervisor gone but VRAM free=${free}MiB < $MinFreeVramMiB"
        Start-Sleep -Seconds $PollSeconds
        continue
    }
    Log-Line "launching supervisor (free VRAM ${free}MiB)"
    # 先把上一批里已知失败、且本批已按 -r2 重跑的那条臂标成 done（否则 watchdog 会
    # 因为 pending!=done 反复拉起重启一个没有 queued 任务的 supervisor）。
    $stateFile = Join-Path $logDir 'supervisor_state.json'
    if (Test-Path -LiteralPath $stateFile) {
        try {
            $st = Get-Content -LiteralPath $stateFile -Raw -Encoding UTF8 | ConvertFrom-Json
            $supersede = @('R50DC-SPARC-v3-agg')
            $failed = @($st.jobs | Where-Object { $_.status -eq 'failed' })
            $unknown = @($failed | Where-Object { $supersede -notcontains $_.name })
            if ($unknown.Count -gt 0) {
                Log-Line ("abort: unexpected failed arms {0}; needs human review before this batch" -f
                          (($unknown | ForEach-Object { $_.name }) -join ','))
                exit 2
            }
            foreach ($f in $failed) {
                $f.status = 'done'
                $f.note = 'superseded: rerun as -r2 in rhd64_sched_fgrx_20261130.csv'
                Log-Line "state: $($f.name) failed -> done (superseded by -r2)"
            }
            if ($failed.Count -gt 0) {
                $tmp = "$stateFile.tmp"
                $st | ConvertTo-Json -Depth 8 | Out-File -FilePath $tmp -Encoding UTF8
                Move-Item -LiteralPath $tmp -Destination $stateFile -Force
            }
        } catch {
            Log-Line "warn: could not normalise previous state: $($_.Exception.Message)"
        }
    }
    $p = Start-Process -FilePath $ps -WindowStyle Hidden -PassThru -ArgumentList @(
        '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $sup, '-Manifest', $Manifest, '-Root', $Root)
    Start-Sleep -Seconds 25
    if ($null -ne (Get-Process -Id $p.Id -ErrorAction SilentlyContinue)) {
        Log-Line "supervisor up as PID $($p.Id)"
        exit 0
    }
    Log-Line "supervisor exited immediately (lock race?), retrying"
    Start-Sleep -Seconds $PollSeconds
}
Log-Line "abort: deadline reached without launching"
exit 1
