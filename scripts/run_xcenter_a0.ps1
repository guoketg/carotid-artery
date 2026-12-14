# 2026-11-25 跨中心零样本矩阵（a0 协议，纯推理）：3 结构 × 2 宿主 × 两个方向 = 12 条
#
# 老师要求跨中心测试：某中心训练出的 a0 best-val 权重，直接跑另一中心 test 集。
# 结构三档：baseline / DDBE(lapf+nolf) / WRDM(lapf)；宿主两档：PlainUNet、R50+DecoderCup(vitL0)。
# 逐条串行、单进程；结果写 logs\queue\cross_center_a0.csv，逐例 csv 写 logs\queue\cross_center_a0_cases\。
#
# 用法：powershell -ExecutionPolicy Bypass -File scripts\run_xcenter_a0.ps1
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

$P = "TU_pretrain_R50-ViT-B_16_skip3_epo100_bs8_lr0.0001_224_s42_"
$Q = "TU_pretrain_R50-ViT-B_16_skip3_vitL0_epo100_bs8_lr0.0001_224_s42_"

$unet = @("--arch", "unet", "--unet_style", "plain", "--unet_base", "64")
$r50  = @("--arch", "baseline", "--vit_layers", "0")
$ddbeU = @("--ddbe", "4", "--ddbe_hf_op", "lapf", "--ddbe_nolf", "1")
$ddbeR = @("--bdfr_v2", "1", "--bdfr_wave_op", "lapf", "--bdfr_nolf", "1")
$wrdm  = @("--dec_wrmm", "1", "--dec_wrmm_op", "lapf")

$jobs = @(
    @{ tag="U-base-SPARC2ZN";  train="SPARC";    test="Zhongnan"; snap="${P}SPARC_lbcedicesum_punet_a0rec_adamw_clip1";           a=$unet },
    @{ tag="U-ddbe-SPARC2ZN";  train="SPARC";    test="Zhongnan"; snap="${P}SPARC_ddbe4_ddhflapf_nolf_lbcedicesum_punet_a0rec_adamw_clip1"; a=$unet + $ddbeU },
    @{ tag="U-wrdm-SPARC2ZN";  train="SPARC";    test="Zhongnan"; snap="${P}SPARC_lbcedicesum_punet_dwrmm1_lapf_a0rec_adamw_clip1"; a=$unet + $wrdm },
    @{ tag="R-base-SPARC2ZN";  train="SPARC";    test="Zhongnan"; snap="${Q}SPARC_lbcedicesum_a0rec_adamw_clip1";                 a=$r50 },
    @{ tag="R-ddbe-SPARC2ZN";  train="SPARC";    test="Zhongnan"; snap="${Q}SPARC_bdfr2_na_bwlapf_bwnolf_lbcedicesum_a0rec_adamw_clip1";  a=$r50 + $ddbeR },
    @{ tag="R-wrdm-SPARC2ZN";  train="SPARC";    test="Zhongnan"; snap="${Q}SPARC_lbcedicesum_dwrmm1_lapf_a0rec_adamw_clip1";     a=$r50 + $wrdm },
    @{ tag="U-base-ZN2SPARC";  train="Zhongnan"; test="SPARC";    snap="${P}Zhongnan_lbcedicesum_punet_a0rec_adamw_clip1";        a=$unet },
    @{ tag="U-ddbe-ZN2SPARC";  train="Zhongnan"; test="SPARC";    snap="${P}Zhongnan_ddbe4_ddhflapf_nolf_lbcedicesum_punet_a0rec_adamw_clip1"; a=$unet + $ddbeU },
    @{ tag="U-wrdm-ZN2SPARC";  train="Zhongnan"; test="SPARC";    snap="${P}Zhongnan_lbcedicesum_punet_dwrmm1_lapf_a0rec_adamw_clip1"; a=$unet + $wrdm },
    @{ tag="R-base-ZN2SPARC";  train="Zhongnan"; test="SPARC";    snap="${Q}Zhongnan_lbcedicesum_a0rec_adamw_clip1";              a=$r50 },
    @{ tag="R-ddbe-ZN2SPARC";  train="Zhongnan"; test="SPARC";    snap="${Q}Zhongnan_bdfr2_na_bwlapf_bwnolf_lbcedicesum_a0rec_adamw_clip1"; a=$r50 + $ddbeR },
    @{ tag="R-wrdm-ZN2SPARC";  train="Zhongnan"; test="SPARC";    snap="${Q}Zhongnan_lbcedicesum_dwrmm1_lapf_a0rec_adamw_clip1";  a=$r50 + $wrdm }
)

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
                @("--ckpt", $snapPath, "--train_subset", $job.train,
                  "--test_subset", $job.test, "--tag", $job.tag, "--case_out", $caseOut)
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
Write-Host "[xcenter_a0] finished"
