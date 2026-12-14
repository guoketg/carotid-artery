# cbDice（MICCAI 2024）叠在 FCCF 宿主上的 4 格筛选 + 权重敏感性。
# 4 格 = {R50 bs16, U-Net base32} x {SPARC, Zhongnan}，seed 42；
# 另附 U-Net 上 w=0.3 的两格，用于确认权重方向（不参与一致性判据）。
# 严格串行：同一时刻只允许一个 train.py。
$ErrorActionPreference = "Continue"
$py        = 'E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe'
$root      = 'E:\mkl\code\python_code\carotid-artery'
$logDir    = Join-Path $root 'logs\queue'
$statusCsv = Join-Path $logDir 'cbdice_4cell_status.csv'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
if (-not (Test-Path $statusCsv)) { 'job,subset,seed,backbone,w,exit,minutes' | Out-File -FilePath $statusCsv -Encoding utf8 }

function Wait-GpuFree {
    while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*train.py*' }) { Start-Sleep -Seconds 20 }
}

$seed = 42
$common = @(
    'train.py','--dataset','Carotid','--list_dir','./lists/lists_official','--recipe','a0',
    '--grad_accum','1','--max_epochs','100','--eval_test_every','0','--loss','bce_dice_sum',
    '--fgr','1','--fgr_pos','dec','--fgr_mode','whole','--fgr_cross','1','--fgr_band','split',
    '--cbdice_w','0.1'
)
$jobs = @(
    @{ back='unet32'; subset='SPARC';    w='0.1'; tag='u32_cbdice_w010' },
    @{ back='unet32'; subset='Zhongnan'; w='0.1'; tag='u32_cbdice_w010' },
    @{ back='r50';    subset='SPARC';    w='0.1'; tag='r50bs16_cbdice_w010' },
    @{ back='r50';    subset='Zhongnan'; w='0.1'; tag='r50bs16_cbdice_w010' },
    @{ back='unet32'; subset='SPARC';    w='0.3'; tag='u32_cbdice_w030' },
    @{ back='unet32'; subset='Zhongnan'; w='0.3'; tag='u32_cbdice_w030' }
)

foreach ($j in $jobs) {
    Wait-GpuFree
    $extra = if ($j.back -eq 'unet32') {
        @('--arch','unet','--unet_style','plain','--unet_base','32','--batch_size','16')
    } else {
        @('--arch','baseline','--vit_layers','0','--allow_legacy_tu','0','--batch_size','16')
    }
    $trainArgs = @($common[0..($common.Length-3)]) + @('--cbdice_w',$j.w) + $extra + @('--subset',$j.subset,'--seed',"$seed",'--tag',$j.tag)
    $name = "$($j.back)_$($j.subset)_s${seed}_w$($j.w)"
    Write-Output "[run] $name"
    $t0 = Get-Date
    Push-Location $root
    & $py @trainArgs *> (Join-Path $logDir "$name.log")
    $ec = $LASTEXITCODE
    Pop-Location
    $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    "$name,$($j.subset),$seed,$($j.back),$($j.w),$ec,$mins" | Out-File -FilePath $statusCsv -Append -Encoding utf8
    Write-Output "[done] $name exit=$ec ${mins}min"
}
Write-Output '[queue_cbdice_4cell] finished'
