# 2026-12-16：WMREN（IJCAI 2025）完整结构复现队列
# 结构：--arch wmren --wmren_enc wrmm（4 级 WRDM 双分支下采样 + MLKM），Haar 小波基，
#       解码器保留 REM（SAFM + CREM），不开启任何 --wmren_ablate。
# 损失：--loss ce_dice46（原文 0.4 CE + 0.6 Dice）。
# 调度：与表 2 其余方法一致，走 A0（AdamW 1e-4、100 epoch、bs16），便于横向比较；
#       原文的 SGD 0.05 / 400 epoch 不复用，表注需写明。
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root 'venv\Scripts\python.exe'
$logDir = Join-Path $root 'logs\queue'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'

$common = @('train.py', '--dataset', 'Carotid', '--list_dir', './lists/lists_official',
    '--root_path', 'H:\zc\SPARC\SPARC',
    '--recipe', 'a0', '--img_size', '224', '--num_workers', '1', '--eval_test_every', '0',
    '--max_epochs', '100', '--batch_size', '16',
    '--arch', 'wmren', '--wmren_enc', 'wrmm', '--wmren_wave_op', 'haar',
    '--loss', 'ce_dice46', '--tag', 'wmren_w2')

$jobs = @()
foreach ($ds in 'SPARC', 'Zhongnan') {
    foreach ($seed in 42, 317, 1029) {
        $jobs += @{ name = "wmren-w2-s$seed-$ds"; args = @('--subset', $ds, '--seed', "$seed") }
    }
}

$statusPath = Join-Path $logDir 'queue_wmren_status.csv'
if (-not (Test-Path $statusPath)) { 'job,log,exit_code' | Out-File -FilePath $statusPath -Encoding utf8 }
$done = @{}
Import-Csv $statusPath | ForEach-Object { if ($_.exit_code -eq '0') { $done[$_.job] = $true } }

foreach ($j in $jobs) {
    if ($done.ContainsKey($j.name)) { Write-Output "[skip] $($j.name)"; continue }
    $ts = Get-Date -Format 'yyyyMMdd_HHmmss'
    $log = Join-Path $logDir ("wmren_{0}_{1}.log" -f $j.name, $ts)
    $err = "$log.err"
    Write-Output ("[{0}] START {1}" -f (Get-Date -Format 'HH:mm:ss'), $j.name)
    $p = Start-Process -FilePath $py -ArgumentList ($common + $j.args) -WorkingDirectory $root `
        -RedirectStandardOutput $log -RedirectStandardError $err -PassThru -NoNewWindow
    while (-not $p.HasExited) {
        Start-Sleep -Seconds 30
        $t = (Get-Item $log).LastWriteTime
        if (Test-Path $err) {
            $t2 = (Get-Item $err).LastWriteTime
            if ($t2 -gt $t) { $t = $t2 }
        }
        if ($t -lt (Get-Date).AddMinutes(-20)) {
            Write-Output ("[{0}] STALL {1}" -f (Get-Date -Format 'HH:mm:ss'), $j.name)
            Stop-Process -Id $p.Id -Force
            Start-Sleep -Seconds 5
            break
        }
    }
    $code = $p.ExitCode
    if ($null -eq $code) { $code = -1 }
    $sum = ''
    if (Test-Path $log) {
        $hit = Get-Content $log | Select-String 'test summary' | Select-Object -Last 1
        if ($hit) { $sum = $hit.Line.Trim() }
    }
    Write-Output ("[{0}] END {1} exit={2} | {3}" -f (Get-Date -Format 'HH:mm:ss'), $j.name, $code, $sum)
    Add-Content -Path $statusPath -Value ("{0},{1},{2}" -f $j.name, $log, $code) -Encoding utf8
    Start-Sleep -Seconds 10
}
Write-Output 'ALL DONE'
