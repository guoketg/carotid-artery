param(
    [int]$WaitPid = 55892,
    [string]$Manifest = "E:\mkl\code\python_code\carotid-artery\scripts\manifests\attr_unet_sparc_attribution_20261202.csv"
)
$ErrorActionPreference = "SilentlyContinue"
while (Get-Process -Id $WaitPid) {
    Start-Sleep -Seconds 60
}
Start-Sleep -Seconds 10
& powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "E:\mkl\code\python_code\carotid-artery\scripts\start_queue_bg.ps1" -Manifest $Manifest
