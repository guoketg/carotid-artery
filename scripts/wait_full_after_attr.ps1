param(
    [int]$WaitPid = 76200,
    [string]$Manifest = "E:\mkl\code\python_code\carotid-artery\scripts\manifests\full_new_losses_unet_sparc_zn_20261202.csv"
)
$ErrorActionPreference = "Continue"
while (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue) {
    Start-Sleep -Seconds 60
}
Start-Sleep -Seconds 30
for ($i = 0; $i -lt 6; $i++) {
    $out = & powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "E:\mkl\code\python_code\carotid-artery\scripts\start_queue_bg.ps1" -Manifest $Manifest 2>&1 | Out-String
    if ($out -match 'queue started' -or $out -match 'supervisor_started') {
        break
    }
    Start-Sleep -Seconds 60
}
