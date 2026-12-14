# 严格按同组研究生的 U-Net 配置（PlainUNet base_channel=32、batch 16）跑 Ours：
#   Stage 1: FCCF 基线 100ep, bs16, recipe a0 (AdamW 1e-4/wd0.01/cosine/clip1.0)
#   Stage 2: SFT 15ep, lr 1e-5 再退火, init=Stage1 best
# 3 seeds (42/317/1029) x 2 数据集 (SPARC/Zhongnan)。
# 队列会等当前训练结束后再启动（launch lock + Get-TrainingProcess）。
param([switch]$DryRun)
$ErrorActionPreference = "Continue"
$DryRunFlag = [bool]$DryRun

$Root      = "E:\mkl\code\python_code\carotid-artery"
$Python    = Join-Path $Root "venv\Scripts\python.exe"
$ModelRoot = "E:\mkl\code\python_code\model\TU_Carotid224"
. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 65

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$statusPath = Join-Path $logDir "queue_unet32_ours_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}

$fccfCommon = @(
    "train.py","--dataset","Carotid","--list_dir","./lists/lists_official","--recipe","a0",
    "--batch_size","16","--grad_accum","1","--max_epochs","100","--eval_test_every","0",
    "--arch","unet","--unet_style","plain","--unet_base","32",
    "--fgr","1","--fgr_pos","dec","--fgr_mode","whole","--fgr_cross","1","--fgr_band","split",
    "--loss","bce_dice_sum"
)
$sftCommon = @(
    "train.py","--dataset","Carotid","--list_dir","./lists/lists_official","--recipe","a0",
    "--batch_size","8","--grad_accum","1","--max_epochs","15","--eval_test_every","0",
    "--arch","unet","--unet_style","plain","--unet_base","32",
    "--fgr","1","--fgr_pos","dec","--fgr_mode","whole","--fgr_cross","1","--fgr_band","split",
    "--loss","bce_dice_sum","--base_lr","1e-5"
)

function Run-Job([string]$name, [string[]]$argsList, [string]$kind) {
    while ((-not $script:DryRunFlag) -and ((Get-TrainingProcess) -or (Get-OtherQueue))) {
        Write-Host "[$name] busy, waiting 60s... blocked by: $(Get-BlockReason)"
        Start-Sleep -Seconds 60
    }
    if ($script:DryRunFlag) { Write-Host "[$name] $Python $($argsList -join ' ')"; return 0 }

    $lock = Enter-LaunchLock
    if (-not (Wait-GpuQuiet -QuietSec 8)) {
        Write-Host "[$name] gpu not quiet after lock, skip"
        Exit-LaunchLock -LockPath $lock
        return -1
    }
    $ts   = Get-Date -Format "yyyyMMdd_HHmmss"
    $safe = (($name -replace '[^A-Za-z0-9]+','_').ToLower())
    $jobLog = Join-Path $logDir "${safe}_${ts}_$kind.log"
    $start = Get-Date
    Push-Location $Root
    & $Python @argsList *> $jobLog
    $code = $LASTEXITCODE
    Pop-Location
    Exit-LaunchLock -LockPath $lock
    $end = Get-Date
    $min = [math]::Round(($end - $start).TotalMinutes, 1)
    "$name,$start,$end,$min,$code,$jobLog" | Out-File -FilePath $statusPath -Append -Encoding utf8
    Write-Host "[$name] end exit=$code ${min}min"
    return $code
}

foreach ($seed in 42, 317, 1029) {
    foreach ($sub in "SPARC", "Zhongnan") {
        $t0 = Get-Date
        $c1 = Run-Job "U32-FCCF-$sub-s$seed" ($fccfCommon + @("--seed","$seed","--subset",$sub,"--tag","unet32_fccf")) "fccf"
        if ($c1 -ne 0) { Write-Host "[U32-FCCF-$sub-s$seed] failed, skip SFT"; continue }
        if ($script:DryRunFlag) { continue }

        $d = Get-ChildItem $ModelRoot -Directory |
             Where-Object { $_.Name -match "_s${seed}_${sub}_" -and $_.LastWriteTime -ge $t0 } |
             Sort-Object LastWriteTime -Descending | Select-Object -First 1
        if (-not $d) { Write-Host "[U32-SFT-$sub-s$seed] no snapshot dir found, skip"; continue }
        $ck = Join-Path $d.FullName "best_model.pth"
        if (-not (Test-Path $ck)) { Write-Host "[U32-SFT-$sub-s$seed] no best_model.pth in $($d.Name), skip"; continue }

        Run-Job "U32-SFT-$sub-s$seed" ($sftCommon + @("--init_ckpt",$ck,"--seed","$seed","--subset",$sub,"--tag","unet32_sft")) "sft" | Out-Null
    }
}
Write-Host "[queue_unet32_ours] finished"
