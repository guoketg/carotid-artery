# 2026-12-14：把二阶段微调改成「每个 seed 从各自的 FCCF 权重初始化」
# 覆盖 s317 / s1029（s42 原本就是同源，直接复用），骨干 R50 与 U-Net，两个数据集。
# 口径与既有 SFT 一致：A0、15 epoch、lr 1e-5、bs4+ga2（R50）/ bs8（U-Net）、同一个 FCCF 配置。
# 新 tag 用 sft_r50m / sft_u32m，避免覆盖旧的共享 s42 初始化目录。
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root 'venv\Scripts\python.exe'
$model = 'C:\Users\dell\Downloads\model\TU_Carotid224'
$logDir = Join-Path $root 'logs\queue'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'

$common = @('train.py', '--dataset', 'Carotid', '--list_dir', './lists/lists_official',
    '--root_path', 'H:\zc\SPARC\SPARC',
    '--recipe', 'a0', '--img_size', '224', '--num_workers', '1', '--eval_test_every', '0',
    '--max_epochs', '15', '--base_lr', '1e-05', '--loss', 'bce_dice_sum',
    '--fgr', '1', '--fgr_pos', 'dec', '--fgr_mode', 'whole', '--fgr_cross', '1', '--fgr_band', 'split')

$jobs = @()
foreach ($seed in 317, 1029) {
    foreach ($ds in 'SPARC', 'Zhongnan') {
        $r50 = Get-ChildItem $model -Directory -Filter "*_epo100_bs8_lr0.0001_224_s${seed}_${ds}_fgrcsp_lbcedicesum_repro_fccf_r50_*" | Select-Object -First 1
        $u32 = Get-ChildItem $model -Directory -Filter "*_epo100_bs16_lr0.0001_224_s${seed}_${ds}_fgrcsp_lbcedicesum_punet_c32_repro_fccf_u32_*" | Select-Object -First 1
        if (-not $r50 -or -not $u32) { Write-Output "MISSING FCCF for s$seed $ds"; continue }
        $jobs += @{
            name = "r50-s$seed-$ds"; ds = $ds; seed = $seed; tag = 'sft_r50m'
            args = @('--subset', $ds, '--seed', "$seed", '--arch', 'baseline', '--vit_layers', '0',
                     '--batch_size', '4', '--grad_accum', '2',
                     '--init_ckpt', (Join-Path $r50.FullName 'best_model.pth'), '--tag', 'sft_r50m')
        }
        $jobs += @{
            name = "u32-s$seed-$ds"; ds = $ds; seed = $seed; tag = 'sft_u32m'
            args = @('--subset', $ds, '--seed', "$seed", '--arch', 'unet', '--unet_style', 'plain',
                     '--unet_base', '32', '--batch_size', '8', '--grad_accum', '1',
                     '--init_ckpt', (Join-Path $u32.FullName 'best_model.pth'), '--tag', 'sft_u32m')
        }
    }
}

$statusPath = Join-Path $logDir 'queue_sft_sameseed_status.csv'
if (-not (Test-Path $statusPath)) { 'job,log,exit_code' | Out-File -FilePath $statusPath -Encoding utf8 }
$done = @{}
Import-Csv $statusPath | ForEach-Object {
    if ($_.exit_code -eq '0') { $done[$_.job] = $true }
}

foreach ($j in $jobs) {
    if ($done.ContainsKey($j.name)) { Write-Output "[skip] $($j.name)"; continue }
    $ts = Get-Date -Format 'yyyyMMdd_HHmmss'
    $log = Join-Path $logDir ("{0}_{1}.log" -f $j.tag, $ts)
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
        if ($t -lt (Get-Date).AddMinutes(-15)) {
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
