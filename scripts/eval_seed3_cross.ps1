# 跨中心零样本：3seed FGR / DDBE+FGR 叠加 / 门控 RHD 三组新快照的双向推理（纯推理，串行，单进程）
# 用法：powershell -File scripts\eval_seed3_cross.ps1 -Group seed3
#       powershell -File scripts\eval_seed3_cross.ps1 -Group combo
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [string]$Group = "seed3"
)
$ErrorActionPreference = 'Stop'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'
$snapRoot = 'E:\mkl\code\python_code\model\TU_Carotid224'
$P = 'TU_pretrain_R50-ViT-B_16_skip3_epo100_bs8_lr0.0001_224_'
$U = @('--arch', 'unet', '--unet_style', 'plain', '--unet_base', '64')
$FGR = @('--fgr', '1')
$DDBE_LAPF = @('--ddbe', '4', '--ddbe_hf_op', 'lapf', '--ddbe_nolf', '1')
$out = 'logs\queue\cross_center_a0_seed3.csv'

$jobs = @()
if ($Group -eq 'seed3') {
    foreach ($s in 317, 1029) {
        foreach ($site in 'SPARC', 'Zhongnan') {
            $snap = $P + "s${s}_${site}_fgr_lbcedicesum_punet_a0rec_adamw_clip1"
            $other = if ($site -eq 'SPARC') { 'Zhongnan' } else { 'SPARC' }
            $tagBase = "U-fgr-s$s-$site"
            $jobs += @{ tag = "$tagBase-self"; snap = $snap; a = $U + $FGR; tr = $site; te = $site }
            $jobs += @{ tag = "$tagBase-2other"; snap = $snap; a = $U + $FGR; tr = $site; te = $other }
        }
    }
} else {
    foreach ($site in 'SPARC', 'Zhongnan') {
        $other = if ($site -eq 'SPARC') { 'Zhongnan' } else { 'SPARC' }
        $jobs += @{ tag = "U-ddbeFGR-$site-self"; snap = ($P + "s42_${site}_ddbe4_ddhflapf_nolf_fgr_lbcedicesum_punet_a0rec_adamw_clip1"); a = $U + $DDBE_LAPF + $FGR; tr = $site; te = $site }
        $jobs += @{ tag = "U-ddbeFGR-$site-2other"; snap = ($P + "s42_${site}_ddbe4_ddhflapf_nolf_fgr_lbcedicesum_punet_a0rec_adamw_clip1"); a = $U + $DDBE_LAPF + $FGR; tr = $site; te = $other }
        $jobs += @{ tag = "U-gatedRHD-$site-self"; snap = ($P + "s42_${site}_fgr_lrhd_TsymW0.5I6_bcedicesum_gG1.0_punet_a0rec_adamw_clip1"); a = $U + $FGR; tr = $site; te = $site }
        $jobs += @{ tag = "U-gatedRHD-$site-2other"; snap = ($P + "s42_${site}_fgr_lrhd_TsymW0.5I6_bcedicesum_gG1.0_punet_a0rec_adamw_clip1"); a = $U + $FGR; tr = $site; te = $other }
    }
}

foreach ($j in $jobs) {
    $sp = Join-Path $snapRoot $j.snap
    $case = "logs\queue\cross_center_a0_cases\$($j.tag)_cases.csv"
    & $Python (Join-Path $Root 'eval_cross_center_a0.py') @($j.a) --ckpt $sp --train_subset $j.tr --test_subset $j.te --tag $j.tag --out $out --case_out $case 2>&1 |
        Where-Object { $_ -match 'dice=|Error|Traceback' } | ForEach-Object { "  $_" }
}
"[$Group] done"
