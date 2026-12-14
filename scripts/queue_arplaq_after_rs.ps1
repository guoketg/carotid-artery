# 等 R_S 跑完后接管 GPU：先暂停归因队列，跑 ArPlaq 公开数据集，再恢复剩余归因臂。
$ErrorActionPreference = 'Continue'
Set-Location 'E:\mkl\code\python_code\carotid-artery'
Write-Output "[watch] $(Get-Date -Format s) waiting for ATTR3_R_S"

while ($true) {
  $rs = Get-CimInstance Win32_Process -Filter "name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine -like '*train.py*' -and $_.CommandLine -like '*ATTR3_R_S*' }
  if (-not $rs) { break }
  Start-Sleep -Seconds 15
}
Start-Sleep -Seconds 3

# 暂停归因队列：杀掉 queue_attr_rs_v2 以及它可能已经启动的 R_A
Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
  $_.CommandLine -and (
    $_.CommandLine -like '*queue_attr_rs_v2*' -or
    ($_.CommandLine -like '*train.py*' -and $_.CommandLine -like '*ATTR3_R_A*')
  )
} | ForEach-Object {
  Write-Output "[watch] stop PID $($_.ProcessId): $($_.Name)"
  Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Seconds 3

Write-Output "[watch] $(Get-Date -Format s) starting ArPlaq queue"
& powershell -NoProfile -ExecutionPolicy Bypass -File 'scripts\queue_arplaq.ps1'
Write-Output "[watch] $(Get-Date -Format s) ArPlaq done, resuming attribution"

& powershell -NoProfile -ExecutionPolicy Bypass -File 'scripts\queue_attr_remaining.ps1'
Write-Output "[watch] $(Get-Date -Format s) all done"
