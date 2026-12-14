# 表 2 补齐队列：XNet / GobletNet / FDFUNet × SPARC / Zhongnan × seed 42/317/1029
# 24 GB 卡上 bs16 会让 XNet 打满显存卡死（24255/24576 MiB），统一改 bs8 + ga2
# （有效 batch 仍为 16），A0 其余配置不变；表注需注明该 batch 口径差异。
# 单臂 15 分钟无日志更新由看门狗终止并继续下一项。
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root 'venv\Scripts\python.exe'
$logDir = Join-Path $root 'logs\queue'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'

$common = @('train.py', '--dataset', 'Carotid', '--list_dir', './lists/lists_official',
    '--root_path', 'H:\zc\SPARC\SPARC', '--recipe', 'a0', '--img_size', '224',
    '--num_workers', '1', '--eval_test_every', '0', '--max_epochs', '100',
    '--batch_size', '8', '--grad_accum', '2', '--unet_base', '32')

$arms = @(
    @{ n = 'xnet';   a = @('--arch', 'xnet');                          tag = 'repro_u32_xnet' },
    @{ n = 'goblet'; a = @('--arch', 'gobletnet');                     tag = 'repro_u32_goblet' },
    @{ n = 'fdf';    a = @('--arch', 'fdfunet', '--fdfunet_variant', 'full'); tag = 'repro_u32_fdf' }
)

$statusPath = Join-Path $logDir 'queue_table2_fill_status.csv'
if (-not (Test-Path $statusPath)) {
    'job,log,exit_code' | Out-File -FilePath $statusPath -Encoding utf8
}
$done = @{}
Import-Csv $statusPath | ForEach-Object { if ($_.exit_code -eq '0') { $done[$_.job] = $true } }

foreach ($seed in 42, 317, 1029) {
    foreach ($arm in $arms) {
        foreach ($ds in 'SPARC', 'Zhongnan') {
            $job = "T2-$($arm.n)-$ds-s$seed"
            if ($done.ContainsKey($job)) { Write-Output "[skip] $job"; continue }
            $ts = Get-Date -Format 'yyyyMMdd_HHmmss'
            $log = Join-Path $logDir ("t2_{0}_{1}_s{2}_{3}.log" -f $arm.n, $ds.ToLower(), $seed, $ts)
            $err = "$log.err"
            $runArgs = $common + $arm.a + @('--subset', $ds, '--seed', "$seed", '--tag', $arm.tag)
            Write-Output ("[{0}] START {1}" -f (Get-Date -Format 'HH:mm:ss'), $job)
            $p = Start-Process -FilePath $py -ArgumentList $runArgs -WorkingDirectory $root `
                -RedirectStandardOutput $log -RedirectStandardError $err -PassThru -NoNewWindow
            while (-not $p.HasExited) {
                Start-Sleep -Seconds 30
                $t = (Get-Item $log).LastWriteTime
                if (Test-Path $err) {
                    $t2 = (Get-Item $err).LastWriteTime
                    if ($t2 -gt $t) { $t = $t2 }
                }
                if ($t -lt (Get-Date).AddMinutes(-15)) {
                    Write-Output ("[{0}] STALL {1}: 15 分钟无日志更新，终止" -f (Get-Date -Format 'HH:mm:ss'), $job)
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
            Write-Output ("[{0}] END {1} exit={2} | {3}" -f (Get-Date -Format 'HH:mm:ss'), $job, $code, $sum)
            Add-Content -Path $statusPath -Value ("{0},{1},{2}" -f $job, $log, $code) -Encoding utf8
            Start-Sleep -Seconds 10
        }
    }
}
Write-Output 'ALL DONE'
