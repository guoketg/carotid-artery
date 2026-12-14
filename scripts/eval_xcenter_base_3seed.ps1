# 跨中心零样本：基线 3-seed 补齐（纯推理，串行，单进程，2026-11-26）
#
# 背景：FGR 的跨中心已是 3 seed（SPARC->ZN 90.88±0.22、ZN->SPARC 87.78±0.36），
#   但同表 baseline 的跨中心只有 seed 42（域内 88.83 / 90.47，跨中心 89.55 / 84.85 …），
#   配对检验里方差不对等。本脚本只补基线 seed 317 / 1029 的跨中心格（域内格由训练收口时已有）。
#
# 八条 = {PlainUNet, R50+DecoderCup} × {SPARC->ZN, ZN->SPARC} × {317, 1029}
#   口径与训练完全一致：--recipe a0 / lists_official / bs8+ga1 / 100 ep / best-val 权重，
#   推理端 --a0_prep 1（默认即为 1，缺了域内复现会崩到 57 那种数）。
#
# 用法：powershell -ExecutionPolicy Bypass -File scripts\eval_xcenter_base_3seed.ps1
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [string]$Only = "",
    [switch]$DryRun
)

$ErrorActionPreference = "Continue"
$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

$PU = "TU_pretrain_R50-ViT-B_16_skip3_epo100_bs8_lr0.0001_224_s{0}_{1}_lbcedicesum_punet_a0rec_adamw_clip1"
$PR = "TU_pretrain_R50-ViT-B_16_skip3_vitL0_epo100_bs8_lr0.0001_224_s{0}_{1}_lbcedicesum_a0rec_adamw_clip1"

$unet = @("--arch", "unet", "--unet_style", "plain", "--unet_base", "64")
$r50  = @("--arch", "baseline", "--vit_layers", "0")
$out  = "logs\queue\cross_center_a0_base3seed.csv"

$jobs = @()
foreach ($s in 317, 1029) {
    foreach ($pair in @(@{tr="SPARC"; te="Zhongnan"}, @{tr="Zhongnan"; te="SPARC"})) {
        $jobs += @{ tag="U-base-s$s-$($pair.tr)2$($pair.te)"; snap=($PU -f $s, $pair.tr); a=$unet; tr=$pair.tr; te=$pair.te }
        $jobs += @{ tag="R-base-s$s-$($pair.tr)2$($pair.te)"; snap=($PR -f $s, $pair.tr); a=$r50;  tr=$pair.tr; te=$pair.te }
    }
}

if ($Only) {
    $keep = $Only -split '[,;\s]+' | Where-Object { $_ }
    $jobs = @($jobs | Where-Object { $keep -contains $_.tag })
}

foreach ($job in $jobs) {
    $snapPath = Join-Path "E:\mkl\code\python_code\model\TU_Carotid224" $job.snap
    $w = Join-Path $snapPath "best_model.pth"
    if (-not (Test-Path -LiteralPath $w)) { Write-Host "[$($job.tag)] skip: 没有 best_model.pth"; continue }
    $caseOut = Join-Path $logDir "cross_center_a0_cases\$($job.tag)_cases.csv"
    $argsList = @("eval_cross_center_a0.py") + $job.a +
                @("--ckpt", $snapPath, "--train_subset", $job.tr,
                  "--test_subset", $job.te, "--tag", $job.tag,
                  "--out", $out, "--case_out", $caseOut)
    Write-Host "[$($job.tag)] $Python $($argsList -join ' ')"
    if ($DryRun) { continue }

    $ts = Get-Date -Format "yyyyMMdd_HHmmss"
    $jobLog = Join-Path $logDir "xcenter_$($job.tag)_$ts.log"
    Push-Location $Root
    & $Python @argsList *> $jobLog
    $code = $LASTEXITCODE
    Pop-Location
    Write-Host "[$($job.tag)] exit=$code"
}
Write-Host "[xcenter_base_3seed] finished"
