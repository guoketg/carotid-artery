# 2026-12-18：DMADR（DRDAC 双残差骨架 × DMA 方向支路）+ FCCF 联合臂队列
# 背景：origin/main 33fe0ea 新增 DMADR-Conv 结构图，代码在 2c833ef 的 networks/unet.py；
#       本分支只移植 _DMADRConv 一个类，接入 --enc_conv dmadr。
# 口径与 DMA+FCCF 完全一致，便于逐项对比：u32 宿主（7.24M → 9.89M）、bs16、ga1、A0、100 epoch、
#       DMA 挂编码器 / FCCF 挂解码器、3 seed × 2 数据集 = 6 臂。
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root 'venv\Scripts\python.exe'
$logDir = Join-Path $root 'logs\queue'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'

$baseArgs = @('train.py', '--dataset', 'Carotid', '--list_dir', './lists/lists_official',
    '--root_path', 'H:\zc\SPARC\SPARC',
    '--recipe', 'a0', '--img_size', '224', '--num_workers', '1', '--eval_test_every', '0',
    '--loss', 'bce_dice_sum', '--max_epochs', '100', '--batch_size', '16', '--grad_accum', '1')
$modelArgs = @('--arch', 'unet', '--unet_style', 'plain', '--unet_base', '32',
    '--enc_conv', 'dmadr', '--dec_conv', 'std')
$fccf = @('--fgr', '1', '--fgr_pos', 'dec', '--fgr_mode', 'whole', '--fgr_cross', '1',
    '--fgr_band', 'split')

function Wait-GpuFree {
    while ($true) {
        $used = [int]((nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -split "`n" | Select-Object -First 1)
        if ($used -lt 4096) { return }
        Write-Output ("[{0}] GPU busy ({1} MiB), waiting..." -f (Get-Date -Format 'HH:mm:ss'), $used)
        Start-Sleep -Seconds 120
    }
}

function Invoke-Run {
    param($name, $argsList)
    $ts = Get-Date -Format 'yyyyMMdd_HHmmss'
    $log = Join-Path $logDir ("{0}_{1}.log" -f $name, $ts)
    $err = "$log.err"
    Write-Output ("[{0}] START {1}" -f (Get-Date -Format 'HH:mm:ss'), $name)
    $p = Start-Process -FilePath $py -ArgumentList $argsList -WorkingDirectory $root `
        -RedirectStandardOutput $log -RedirectStandardError $err -PassThru -NoNewWindow
    while (-not $p.HasExited) {
        Start-Sleep -Seconds 30
        $t = (Get-Item $log).LastWriteTime
        if (Test-Path $err) {
            $t2 = (Get-Item $err).LastWriteTime
            if ($t2 -gt $t) { $t = $t2 }
        }
        if ($t -lt (Get-Date).AddMinutes(-20)) {
            Write-Output ("[{0}] STALL {1}" -f (Get-Date -Format 'HH:mm:ss'), $name)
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
    Write-Output ("[{0}] END {1} exit={2} | {3}" -f (Get-Date -Format 'HH:mm:ss'), $name, $code, $sum)
    return @{ code = $code; log = $log; summary = $sum }
}

$statusPath = Join-Path $logDir 'queue_dmadr_fccf_status.csv'
if (-not (Test-Path $statusPath)) { 'job,log,exit_code' | Out-File -FilePath $statusPath -Encoding utf8 }
$done = @{}
Import-Csv $statusPath | ForEach-Object { if ($_.exit_code -eq '0') { $done[$_.job] = $true } }

foreach ($ds in 'SPARC', 'Zhongnan') {
    foreach ($seed in 42, 317, 1029) {
        $name = "dmadrfccf-s$seed-$ds"
        if ($done.ContainsKey($name)) { Write-Output "[skip] $name"; continue }
        Wait-GpuFree
        $r = Invoke-Run $name ($baseArgs + $modelArgs + $fccf +
            @('--subset', $ds, '--seed', "$seed", '--tag', 'dmadrfccf_u32'))
        Add-Content -Path $statusPath -Value ("{0},{1},{2}" -f $name, $r.log, $r.code) -Encoding utf8
        Start-Sleep -Seconds 10
    }
}
Write-Output 'ALL DONE'
