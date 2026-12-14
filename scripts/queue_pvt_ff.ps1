# 2026-12-12：补两行公平对照
#   ① BDFR-Net 用论文原骨干 PVTv2-B2（--arch pvtbdfr）
#   ② FreqFusion 直接接在标准 U-Net 上（--arch unet --unet_style plain --ffusion 1）
# 口径：A0 配方、官方划分、bs16、100 epoch、seed 42/317/1029；
# 单臂 15 分钟无日志更新由看门狗终止并继续下一项。
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root 'venv\Scripts\python.exe'
$logDir = Join-Path $root 'logs\queue'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'
$env:HF_ENDPOINT = 'https://hf-mirror.com'

$common = @('train.py', '--dataset', 'Carotid', '--list_dir', './lists/lists_official',
    '--root_path', 'H:\zc\SPARC\SPARC', '--recipe', 'a0', '--img_size', '224',
    '--num_workers', '1', '--eval_test_every', '0', '--max_epochs', '100',
    '--batch_size', '16', '--grad_accum', '1')

$arms = @(
    @{ n = 'ffunet'; a = @('--arch', 'unet', '--unet_style', 'plain', '--unet_base', '32',
                           '--ffusion', '1');                          tag = 'repro_u32_ff' },
    @{ n = 'pvtbdfr'; a = @('--arch', 'pvtbdfr');                        tag = 'repro_pvtbdfr' }
)

$statusPath = Join-Path $logDir 'queue_pvt_ff_status.csv'
if (-not (Test-Path $statusPath)) { 'job,log,exit_code' | Out-File -FilePath $statusPath -Encoding utf8 }
$done = @{}
Import-Csv $statusPath | ForEach-Object { if ($_.exit_code -eq '0') { $done[$_.job] = $true } }

foreach ($arm in $arms) {
    foreach ($seed in 42, 317, 1029) {
        foreach ($ds in 'SPARC', 'Zhongnan') {
            $job = "$($arm.n)-$ds-s$seed"
            if ($done.ContainsKey($job)) { Write-Output "[skip] $job"; continue }
            $ts = Get-Date -Format 'yyyyMMdd_HHmmss'
            $log = Join-Path $logDir ("{0}_{1}_s{2}_{3}.log" -f $arm.n, $ds.ToLower(), $seed, $ts)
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
