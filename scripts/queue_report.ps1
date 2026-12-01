# Result digest for the carotid queues (2026-11-22).
# Reads the supervisor state (current manifest) and optionally scans recent logs,
# extracting the per-arm `select_val` and `test summary` lines so nobody has to
# open 900 KB logs at 9 am.

param(
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$Scan,
    [int]$RecentHours = 24
)

$ErrorActionPreference = 'Continue'
$logDir = Join-Path $Root 'logs\queue'
$stateFile = Join-Path $logDir 'supervisor_state.json'

function Show-Log {
    param([string]$Name, [string]$LogPath, [string]$Status)
    if (-not $LogPath -or -not (Test-Path -LiteralPath $LogPath)) { return $null }
    $sel = (Select-String -LiteralPath $LogPath -Pattern 'select_val: .*' -ErrorAction SilentlyContinue | Select-Object -Last 1).Line
    $sum = (Select-String -LiteralPath $LogPath -Pattern 'test summary: .*' -ErrorAction SilentlyContinue | Select-Object -Last 1).Line
    $dice = ''; $assd = ''; $hd = ''; $hd95 = ''
    if ($sum -and $sum -match 'dice=([0-9.]+)%') { $dice = $Matches[1] }
    if ($sum -and $sum -match 'assd=([0-9.]+)') { $assd = $Matches[1] }
    if ($sum -and $sum -match 'hd=([0-9.]+)') { $hd = $Matches[1] }
    if ($sum -and $sum -match 'hd95=([0-9.]+)') { $hd95 = $Matches[1] }
    $epoch = ''
    if ($sel -and $sel -match 'epoch (\d+) val_dice=([0-9.]+)%') { $epoch = "$($Matches[1]) / $($Matches[2])" }
    [pscustomobject]@{
        arm = $Name
        status = $Status
        best_ep_val = $epoch
        dice = $dice
        assd = $assd
        hd = $hd
        hd95 = $hd95
        finished = if ($sum) { 'yes' } else { 'no' }
    }
}

if (Test-Path -LiteralPath $stateFile) {
    $st = Get-Content -LiteralPath $stateFile -Raw -Encoding UTF8 | ConvertFrom-Json
    "manifest : $($st.supervisor.manifest)"
    "heartbeat: $($st.supervisor.heartbeat)  phase=$($st.supervisor.phase)"
    ''
    $rows = @()
    foreach ($j in $st.jobs) { $rows += Show-Log -Name $j.name -LogPath $j.log -Status $j.status }
    $rows | Where-Object { $_ } | Format-Table -AutoSize
} else { 'no supervisor state' }

if ($Scan) {
    ''
    "recent logs (last ${RecentHours}h with a test summary):"
    $rows = @()
    Get-ChildItem -LiteralPath $logDir -Filter '*.log' |
        Where-Object { $_.LastWriteTime -gt (Get-Date).AddHours(-$RecentHours) } |
        ForEach-Object {
            $r = Show-Log -Name $_.BaseName -LogPath $_.FullName -Status ''
            if ($r -and $r.finished -eq 'yes') { $rows += $r }
        }
    $rows | Sort-Object arm | Format-Table -AutoSize
}
