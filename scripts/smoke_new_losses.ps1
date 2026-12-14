$ErrorActionPreference = "Continue"
$py = ".\venv\Scripts\python.exe"
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
$logDir = ".\logs\smoke"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$common = @(
    "train.py", "--dataset", "Carotid",
    "--list_dir", "./lists/lists_official",
    "--recipe", "a0", "--seed", "42",
    "--batch_size", "4", "--grad_accum", "1",
    "--max_epochs", "1", "--eval_test_every", "0",
    "--arch", "unet", "--unet_style", "plain", "--unet_base", "64",
    "--subset", "SPARC",
    "--fgr", "1", "--fgr_pos", "dec", "--fgr_mode", "whole",
    "--fgr_cross", "1", "--fgr_band", "split"
)

$jobs = @(
    @{ name = "otblhd"; extra = @("--loss", "otblhd", "--otbl_w", "0.5", "--otbl_hd_w", "0.2", "--otbl_hd_k", "16", "--otbl_hd_tau", "16", "--otbl_spacing_yx", "0.665") },
    @{ name = "cahl"; extra = @("--loss", "cahl", "--cahl_w", "0.1", "--cahl_tau", "8", "--otbl_spacing_yx", "0.665") },
    @{ name = "surfdice"; extra = @("--loss", "surfdice", "--surfdice_w", "0.5", "--surfdice_tau", "4", "--otbl_spacing_yx", "0.665") },
    @{ name = "sdfaux"; extra = @("--loss", "bce_dice_sum", "--sdf", "aux", "--sdf_w", "0.5", "--sdf_tau", "12") }
)

foreach ($j in $jobs) {
    $tag = "smoke_" + $j.name
    $log = Join-Path $logDir ($tag + "_" + $ts + ".log")
    Write-Output ("=== smoke {0} -> {1} ===" -f $j.name, $log)
    $args = $common + $j.extra + @("--tag", $tag)
    & $py @args 2>&1 | Out-File -FilePath $log -Encoding utf8
    if ($LASTEXITCODE -ne 0) {
        Write-Output ("SMOKE FAILED: {0} exit={1}" -f $j.name, $LASTEXITCODE)
        exit $LASTEXITCODE
    }
    Write-Output ("SMOKE OK: {0}" -f $j.name)
}
Write-Output "ALL SMOKE OK"
