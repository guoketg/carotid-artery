# 2026-12-16：SegNet-U-Net 与 Swin-UNet 两个对比基线队列
# 口径：A0（AdamW 1e-4、100 epoch）、bs8 + grad_accum 2（有效 batch 16，与表 2 的
#       XNet/GobletNet/FDFUNet 行一致）、loss=bce_dice_sum、官方划分、3 seed × 2 数据集。
# 权重：SegNet-U-Net 用 torchvision vgg16_bn 的 ImageNet 权重；Swin-UNet 用 timm
#       swin_tiny_patch4_window7_224 的 ImageNet 权重（首层适配单通道）。
# 队列会先等 GPU 空出来（上一批 WMREN 未跑完时自动等待）。
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root 'venv\Scripts\python.exe'
$logDir = Join-Path $root 'logs\queue'
$env:HF_ENDPOINT = 'https://hf-mirror.com'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'

$common = @('train.py', '--dataset', 'Carotid', '--list_dir', './lists/lists_official',
    '--root_path', 'H:\zc\SPARC\SPARC',
    '--recipe', 'a0', '--img_size', '224', '--num_workers', '1', '--eval_test_every', '0',
    '--max_epochs', '100', '--batch_size', '8', '--grad_accum', '2',
    '--loss', 'bce_dice_sum')

$jobs = @()
foreach ($arch in 'swinunet', 'segnetunet') {
    foreach ($ds in 'SPARC', 'Zhongnan') {
        foreach ($seed in 42, 317, 1029) {
            $jobs += @{
                name = "$arch-s$seed-$ds"
                args = @('--subset', $ds, '--seed', "$seed", '--arch', $arch, '--tag', $arch)
            }
        }
    }
}

$statusPath = Join-Path $logDir 'queue_swin_segnet_status.csv'
if (-not (Test-Path $statusPath)) { 'job,log,exit_code' | Out-File -FilePath $statusPath -Encoding utf8 }
$done = @{}
Import-Csv $statusPath | ForEach-Object { if ($_.exit_code -eq '0') { $done[$_.job] = $true } }

foreach ($j in $jobs) {
    if ($done.ContainsKey($j.name)) { Write-Output "[skip] $($j.name)"; continue }
    # 等 GPU 让出来（上一批队列还在跑时）
    while ($true) {
        $used = [int]((nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -split "`n" | Select-Object -First 1)
        if ($used -lt 4096) { break }
        Write-Output ("[{0}] GPU busy ({1} MiB), waiting..." -f (Get-Date -Format 'HH:mm:ss'), $used)
        Start-Sleep -Seconds 120
    }
    $ts = Get-Date -Format 'yyyyMMdd_HHmmss'
    $log = Join-Path $logDir ("{0}_{1}.log" -f $j.name, $ts)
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
