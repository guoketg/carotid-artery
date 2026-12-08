# 等待不确定性门队列（queue_unc_gate.ps1）全部跑完，再自动恢复四方法 3-seed 队列。
# 本脚本名不含 "queue_"，避免被 queue_priority.ps1 的 Get-OtherQueue 误判为并发队列。
param(
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [int]$PollSeconds = 60
)

$ErrorActionPreference = "Continue"

while ($true) {
    $unc = Get-CimInstance Win32_Process -Filter "name='powershell.exe'" |
        Where-Object { $_.CommandLine -match 'queue_unc_gate\.ps1' }
    if (-not $unc) { break }
    Write-Host "[after_unc] uncertainty queue still alive, waiting ${PollSeconds}s..."
    Start-Sleep -Seconds $PollSeconds
}

Start-Sleep -Seconds 15
Write-Host "[after_unc] uncertainty queue finished; starting four-freq queue"
& "C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -ExecutionPolicy Bypass `
    -File (Join-Path $Root "scripts\queue_four_freq_a0_3seed.ps1")
