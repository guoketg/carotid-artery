# 2026-12-16：SegNet-U-Net 与 Swin-UNet 两个对比基线队列（先按 bs16 跑，显存不够才回退）
# 1) 先等 GPU 空闲（WMREN 队列占着时自动等待）；
# 2) 每个网络先做 1 epoch 的 bs16 冒烟：成功则正式臂用 bs16 + ga1，OOM/失败则回退 bs8 + ga2；
# 3) 正式臂：A0、100 epoch、bce_dice_sum、官方划分、3 seed × 2 数据集。
# 权重：SegNet-U-Net 用 torchvision vgg16_bn ImageNet；Swin-UNet 用 timm swin_tiny ImageNet。
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root 'venv\Scripts\python.exe'
$logDir = Join-Path $root 'logs\queue'
$env:HF_ENDPOINT = 'https://hf-mirror.com'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'

$baseArgs = @('train.py', '--dataset', 'Carotid', '--list_dir', './lists/lists_official',
    '--root_path', 'H:\zc\SPARC\SPARC',
    '--recipe', 'a0', '--img_size', '224', '--num_workers', '1', '--eval_test_every', '0',
    '--loss', 'bce_dice_sum')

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

$statusPath = Join-Path $logDir 'queue_swin_segnet_status.csv'
if (-not (Test-Path $statusPath)) { 'job,log,exit_code' | Out-File -FilePath $statusPath -Encoding utf8 }
$done = @{}
Import-Csv $statusPath | ForEach-Object { if ($_.exit_code -eq '0') { $done[$_.job] = $true } }

# 每个网络的 batch 配置：先按 bs16 冒烟，失败回退 bs8+ga2
$cfg = @{}
foreach ($arch in 'swinunet', 'segnetunet') {
    $bs, $ga = 16, 1
    if (-not $done.ContainsKey("smoke16_$arch")) {
        Wait-GpuFree
        $r = Invoke-Run "smoke16_$arch" ($baseArgs + @('--max_epochs', '1', '--batch_size', '16',
                '--grad_accum', '1', '--subset', 'SPARC', '--seed', '42', '--arch', $arch,
                '--tag', "smoke16_$arch"))
        Add-Content -Path $statusPath -Value ("smoke16_{0},{1},{2}" -f $arch, $r.log, $r.code) -Encoding utf8
        if ($r.code -ne 0) { $bs, $ga = 8, 2; Write-Output "[fallback] $arch -> bs8+ga2" }
        else { Write-Output "[ok] $arch -> bs16+ga1" }
    } else {
        $bs, $ga = 16, 1
    }
    $cfg[$arch] = @{ bs = $bs; ga = $ga }
}

foreach ($arch in 'swinunet', 'segnetunet') {
    foreach ($ds in 'SPARC', 'Zhongnan') {
        foreach ($seed in 42, 317, 1029) {
            $name = "$arch-bs$($cfg[$arch].bs)-s$seed-$ds"
            if ($done.ContainsKey($name)) { Write-Output "[skip] $name"; continue }
            Wait-GpuFree
            $r = Invoke-Run $name ($baseArgs + @('--subset', $ds, '--seed', "$seed", '--arch', $arch,
                    '--max_epochs', '100', '--batch_size', "$($cfg[$arch].bs)",
                    '--grad_accum', "$($cfg[$arch].ga)", '--tag', $arch))
            Add-Content -Path $statusPath -Value ("{0},{1},{2}" -f $name, $r.log, $r.code) -Encoding utf8
            Start-Sleep -Seconds 10
        }
    }
}
Write-Output 'ALL DONE'
