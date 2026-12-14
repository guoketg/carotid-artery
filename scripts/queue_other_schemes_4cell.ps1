# 第二批：其余已实现、有公开论文依据的训练期损失，统一单 seed × 2 骨干 × 2 数据集。
#   B-DoU（MICCAI 2023）            --loss bdou --bdou_w 0.5
#   Skeleton Recall（ECCV 2024）    --loss skelrecall --skelrecall_w 0.5 --skelrecall_tube 2
#   ABL（MICCAI 2021）              --loss bce_dice_sum --abl_w 0.2 --abl_warmup 10
# 宿主统一为 FCCF（--fgr ... split+cross），R50 bs16 / U-Net base32 bs16。
$ErrorActionPreference = "Continue"
$py        = 'E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe'
$root      = 'E:\mkl\code\python_code\carotid-artery'
$logDir    = Join-Path $root 'logs\queue'
$statusCsv = Join-Path $logDir 'other_schemes_4cell_status.csv'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
if (-not (Test-Path $statusCsv)) { 'job,subset,seed,backbone,scheme,exit,minutes' | Out-File -FilePath $statusCsv -Encoding utf8 }

function Wait-GpuFree {
    while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*train.py*' }) { Start-Sleep -Seconds 20 }
}

$common = @(
    'train.py','--dataset','Carotid','--list_dir','./lists/lists_official','--recipe','a0',
    '--grad_accum','1','--max_epochs','100','--eval_test_every','0',
    '--fgr','1','--fgr_pos','dec','--fgr_mode','whole','--fgr_cross','1','--fgr_band','split'
)
$schemes = @(
    @{ key='bdou';       args=@('--loss','bdou','--bdou_w','0.5') },
    @{ key='skelrecall'; args=@('--loss','skelrecall','--skelrecall_w','0.5','--skelrecall_tube','2') },
    @{ key='abl';        args=@('--loss','bce_dice_sum','--abl_w','0.2','--abl_warmup','10') }
)
$backs = @(
    @{ key='u32'; args=@('--arch','unet','--unet_style','plain','--unet_base','32','--batch_size','16') },
    @{ key='r50'; args=@('--arch','baseline','--vit_layers','0','--allow_legacy_tu','0','--batch_size','16') }
)

$seed = 42
foreach ($s in $schemes) {
    foreach ($b in $backs) {
        foreach ($sub in 'SPARC','Zhongnan') {
            Wait-GpuFree
            $tag = "$($b.key)_$($s.key)_w"
            $trainArgs = $common + $s.args + $b.args + @('--subset',$sub,'--seed',"$seed",'--tag',$tag)
            $name = "$($b.key)_$($s.key)_${sub}_s$seed"
            Write-Output "[run] $name"
            $t0 = Get-Date
            Push-Location $root
            & $py @trainArgs *> (Join-Path $logDir "$name.log")
            $ec = $LASTEXITCODE
            Pop-Location
            $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
            "$name,$sub,$seed,$($b.key),$($s.key),$ec,$mins" | Out-File -FilePath $statusCsv -Append -Encoding utf8
            Write-Output "[done] $name exit=$ec ${mins}min"
        }
    }
}
Write-Output '[queue_other_schemes_4cell] finished'
