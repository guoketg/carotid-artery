param(
    [string]$Manifest = "E:\mkl\code\python_code\carotid-artery\scripts\manifests\setset_nonot_20261204.csv"
)
$ErrorActionPreference = "Continue"
$root = "E:\mkl\code\python_code\carotid-artery"
Set-Location $root
$py = Join-Path $root "venv\Scripts\python.exe"
$log = Join-Path $root "logs\queue\wait_then_launch_setset.log"
$smokeDir = Join-Path $root "logs\smoke"
New-Item -ItemType Directory -Force -Path $smokeDir | Out-Null

function Write-Log([string]$msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -LiteralPath $log -Value $line -Encoding UTF8
}

# 1) wait until the BURES 3-seed queue (launched by another session) is done
$idle = 0
Write-Log "waiting for BURES 3-seed queue to drain"
while ($idle -lt 120) {
    $sup = @(Get-CimInstance Win32_Process -Filter "name='powershell.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine -like '*queue_gpu_supervisor.ps1*' })
    $tr = @(Get-CimInstance Win32_Process -Filter "name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine -like '*train.py*' })
    if ($sup.Count -eq 0 -and $tr.Count -eq 0) { $idle += 60 } else { $idle = 0 }
    Start-Sleep -Seconds 60
}
Write-Log "GPU idle for 2 min, start CPD 1-epoch smoke"

# 2) 1-epoch GPU smoke for CPD (Chamfer already passed at 09:07)
$common = @(
    "train.py", "--dataset", "Carotid",
    "--list_dir", "./lists/lists_official",
    "--recipe", "a0", "--seed", "42",
    "--batch_size", "8", "--grad_accum", "1",
    "--max_epochs", "1", "--eval_test_every", "0",
    "--arch", "baseline", "--vit_layers", "0",
    "--subset", "SPARC",
    "--fgr", "1", "--fgr_pos", "dec", "--fgr_mode", "whole",
    "--fgr_cross", "1", "--fgr_band", "split"
)
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
$out = Join-Path $smokeDir ("smoke_setset_cpd_" + $ts + ".log")
Write-Log ("smoke setset_cpd -> {0}" -f $out)
$argv = $common + @("--loss", "cpd", "--cpd_w", "0.2", "--cpd_sigma", "0.05",
    "--cpd_outlier", "0.1", "--cpd_mode", "sym", "--otbl_k", "256",
    "--otbl_spacing_yx", "0.665", "--tag", "smoke_setset_cpd")
& $py @argv 2>&1 | Out-File -FilePath $out -Encoding utf8
$code = $LASTEXITCODE
Write-Log ("smoke setset_cpd exit={0}" -f $code)
if ($code -ne 0) {
    Write-Log "CPD smoke failed, full queue NOT launched"
    exit 1
}

# 3) clear a stale launch lock left by a killed supervisor, then launch
$launchLock = Join-Path $env:TEMP "carotid_gpu_launch.lock"
$lockHolders = @(Get-CimInstance Win32_Process -Filter "name='powershell.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -and $_.CommandLine -like '*queue_gpu_supervisor.ps1*' })
$trainers = @(Get-CimInstance Win32_Process -Filter "name='python.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -and $_.CommandLine -like '*train.py*' })
if ($lockHolders.Count -eq 0 -and $trainers.Count -eq 0 -and (Test-Path -LiteralPath $launchLock)) {
    Remove-Item -LiteralPath $launchLock -Force -ErrorAction SilentlyContinue
    Write-Log "removed stale launch lock"
}
Write-Log "CPD smoke passed, launching full non-OT queue"

for ($i = 0; $i -lt 10; $i++) {
    $out = & powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "scripts\start_queue_bg.ps1") -Manifest $Manifest 2>&1 | Out-String
    Write-Log ("launch try {0}: {1}" -f ($i + 1), ($out -replace "`r?`n", " | "))
    if ($out -match 'setset_nonot' -and $out -match 'heartbeat') {
        Start-Sleep -Seconds 6
        $stateFile = Join-Path $root "logs\queue\supervisor_state.json"
        $ok = $false
        if (Test-Path -LiteralPath $stateFile) {
            try {
                $st = Get-Content -LiteralPath $stateFile -Raw -Encoding UTF8 | ConvertFrom-Json
                if ($st.supervisor.manifest -like '*setset_nonot*') { $ok = $true }
            } catch {}
        }
        if ($ok) { Write-Log "launch ok"; break }
    }
    Start-Sleep -Seconds 60
}
