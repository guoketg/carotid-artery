# 频域混合域泛化 pilot（单源，不混数据）：
#   臂 A: SPARC 训练, 无 freqmix (对照)
#   臂 B: SPARC 训练, 批内低频幅度混合 (freqmix)
#   之后分别跨中心评测到 Zhongnan test。
# 先等 R50 的 bs16 队列结束，避免抢卡。
$ErrorActionPreference = "Continue"
$py        = 'E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe'
$root      = 'E:\mkl\code\python_code\carotid-artery'
$modelRoot = 'E:\mkl\code\python_code\model\TU_Carotid224'
$logDir    = Join-Path $root 'logs\queue'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

function Test-R50Running {
    $procs = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'"
    foreach ($p in $procs) {
        if ($p.ProcessId -ne $PID -and $p.CommandLine -like '*queue_r50bs16_tailcvar*') { return $true }
    }
    return $false
}
function Wait-GpuFree {
    while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*train.py*' }) { Start-Sleep -Seconds 15 }
}

while (Test-R50Running) {
    Write-Output '[wait] r50 bs16 queue still running...'
    Start-Sleep -Seconds 60
}

$base = '--dataset Carotid --list_dir ./lists/lists_official --recipe a0 --arch unet --unet_style plain --unet_base 32 --batch_size 16 --grad_accum 1 --max_epochs 100 --eval_test_every 0 --fgr 1 --fgr_pos dec --fgr_mode whole --fgr_cross 1 --fgr_band split --loss bce_dice_sum --subset SPARC --seed 42'

Wait-GpuFree
Write-Output '[run] freqmix pilot: control'
Push-Location $root
& $py train.py $base.Split(' ') --tag unet32_fm_ctrl *> (Join-Path $logDir 'fm_pilot_ctrl.log')
Pop-Location

Wait-GpuFree
Write-Output '[run] freqmix pilot: freqmix'
Push-Location $root
& $py train.py $base.Split(' ') --freqmix 1 --freqmix_ratio 0.1 --freqmix_lam 0.5 --tag unet32_fm_mix *> (Join-Path $logDir 'fm_pilot_mix.log')
Pop-Location

Write-Output '[queue_unet32_freqmix_pilot] training finished'
