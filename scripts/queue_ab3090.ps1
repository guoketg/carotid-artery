# 3090 消融（按 docs/queue_3090_ablation.md 执行）
# 已完成的 A1(std)、A2(std+FCCF)、A4(dmadr+FCCF) 复用既有 3-seed 结果，这里只跑剩余 6 个配置：
#   A3 dmadr / A5 pwres+FCCF / B1 drdac / B2 dmadr_noinner / B3 dmadr_nofuse / B4 dmadr_iso
# 6 配置 × 2 数据集 × 3 seed = 36 次训练，串行。
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root 'venv\Scripts\python.exe'
$logDir = Join-Path $root 'logs\queue'
if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Path $logDir | Out-Null }
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'

$common = @('train.py', '--dataset', 'Carotid', '--list_dir', './lists/lists_official',
    '--root_path', 'H:\zc\SPARC\SPARC', '--recipe', 'a0', '--img_size', '224',
    '--num_workers', '1', '--eval_test_every', '0', '--max_epochs', '100',
    '--batch_size', '16', '--grad_accum', '1',
    '--arch', 'unet', '--unet_style', 'plain', '--unet_base', '32')

$fgr = @('--fgr', '1', '--fgr_pos', 'dec', '--fgr_mode', 'whole', '--fgr_cross', '1', '--fgr_band', 'split')

# 顺序按 queue_3090_ablation.md 的优先级
$configs = @(
    @{ id = 'A3'; enc = 'dmadr';         fccf = $false; tag = 'ab3090_dmadr_nofccf' },
    @{ id = 'A5'; enc = 'pwres';         fccf = $true;  tag = 'ab3090_pwres_fccf' },
    @{ id = 'B1'; enc = 'drdac';         fccf = $false; tag = 'ab3090_drdac_nofccf' },
    @{ id = 'B2'; enc = 'dmadr_noinner'; fccf = $false; tag = 'ab3090_noinner_nofccf' },
    @{ id = 'B3'; enc = 'dmadr_nofuse';  fccf = $false; tag = 'ab3090_nofuse_nofccf' },
    @{ id = 'B4'; enc = 'dmadr_iso';     fccf = $false; tag = 'ab3090_iso_nofccf' }
)

$jobs = @()
foreach ($c in $configs) {
    foreach ($ds in 'SPARC', 'Zhongnan') {
        foreach ($seed in 42, 317, 1029) {
            $a = $common + @('--enc_conv', $c.enc, '--dec_conv', 'std',
                '--subset', $ds, '--seed', "$seed", '--tag', $c.tag)
            if ($c.fccf) { $a = $a + $fgr }
            $jobs += @{
                name = "$($c.id)_$($c.tag)_${ds}_s$seed"
                log  = "ab3090_$($c.tag)_${ds}_s$seed.log"
                args = $a
            }
        }
    }
}

$statusPath = Join-Path $logDir 'queue_ab3090_status.csv'
if (-not (Test-Path $statusPath)) { 'job,log,exit_code' | Out-File -FilePath $statusPath -Encoding utf8 }
$done = @{}
Import-Csv $statusPath | ForEach-Object { if ($_.exit_code -eq '0') { $done[$_.job] = $true } }

foreach ($j in $jobs) {
    if ($done.ContainsKey($j.name)) { Write-Output "[skip] $($j.name)"; continue }
    $log = Join-Path $logDir $j.log
    $err = "$log.err"
    Write-Output ("[{0}] START {1}" -f (Get-Date -Format 'HH:mm:ss'), $j.name)
    $p = Start-Process -FilePath $py -ArgumentList $j.args -WorkingDirectory $root `
        -RedirectStandardOutput $log -RedirectStandardError $err -PassThru -NoNewWindow
    while (-not $p.HasExited) {
        Start-Sleep -Seconds 60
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
    $p.Refresh()
    $code = $p.ExitCode
    if ($null -eq $code) { $code = -1 }
    $sum = ''
    if (Test-Path $log) {
        $hit = Get-Content $log | Select-String 'test summary' | Select-Object -Last 1
        if ($hit) { $sum = $hit.Line.Trim() } else { $code = -1 }
    }
    Write-Output ("[{0}] END {1} exit={2} | {3}" -f (Get-Date -Format 'HH:mm:ss'), $j.name, $code, $sum)
    Add-Content -Path $statusPath -Value ("{0},{1},{2}" -f $j.name, $log, $code) -Encoding utf8
    Start-Sleep -Seconds 10
}
Write-Output 'ALL DONE'
