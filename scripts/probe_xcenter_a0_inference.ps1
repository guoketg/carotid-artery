# 跨中心零样本 探针批（纯推理，11 条，串行，单卡）
# 目的：为"还能挖什么创新点"做低成本证伪验证，不训练、不占队列。
#   A. FGR 跨中心 4 条（FGR 域内增益比 DDBE 还大，但从未测过迁移）
#   B. 带低频版 DDBE 跨中心 4 条（--ddbe_hf_op lap / --bdfr_wave_op lap, nolf=0），与已有 lapf 读数配对比较
#   C. BN 统计量在目标域重估 3 条（--bn_adapt 1，Tent 的统计量那一半）
$ErrorActionPreference = 'Stop'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'
$root = 'E:\mkl\code\python_code\model\TU_Carotid224'
$py = '.\venv\Scripts\python.exe'
$out = 'logs\queue\cross_center_a0_probe.csv'
$UR = 'TU_pretrain_R50-ViT-B_16_skip3_epo100_bs8_lr0.0001_224_s42_'
$RR = 'TU_pretrain_R50-ViT-B_16_skip3_vitL0_epo100_bs8_lr0.0001_224_s42_'

$U = @('--arch', 'unet', '--unet_style', 'plain', '--unet_base', '64')
$R = @('--arch', 'baseline', '--vit_layers', '0')
$DDBE_LAP = @('--ddbe', '4', '--ddbe_hf_op', 'lap', '--ddbe_nolf', '0')
$BDFR_LAP = @('--bdfr_v2', '1', '--bdfr_wave_op', 'lap', '--bdfr_nolf', '0')
$FGR = @('--fgr', '1')
$DDBE_LAPF_U = @('--ddbe', '4', '--ddbe_hf_op', 'lapf', '--ddbe_nolf', '1')
$DDBE_LAPF_R = @('--bdfr_v2', '1', '--bdfr_wave_op', 'lapf', '--bdfr_nolf', '1')

$jobs = @(
    @{ tag = 'U-fgr-SPARC2ZN';    snap = $UR + 'SPARC_fgr_lbcedicesum_punet_a0rec_adamw_clip1';                    arch = $U + $FGR;  tr = 'SPARC';    te = 'Zhongnan'; extra = @() },
    @{ tag = 'U-fgr-ZN2SPARC';    snap = $UR + 'Zhongnan_fgr_lbcedicesum_punet_a0rec_adamw_clip1';                 arch = $U + $FGR;  tr = 'Zhongnan'; te = 'SPARC';    extra = @() },
    @{ tag = 'R-fgr-SPARC2ZN';    snap = $RR + 'SPARC_fgr_lbcedicesum_a0rec_adamw_clip1';                          arch = $R + $FGR;  tr = 'SPARC';    te = 'Zhongnan'; extra = @() },
    @{ tag = 'R-fgr-ZN2SPARC';    snap = $RR + 'Zhongnan_fgr_lbcedicesum_a0rec_adamw_clip1';                       arch = $R + $FGR;  tr = 'Zhongnan'; te = 'SPARC';    extra = @() },
    @{ tag = 'U-ddbeLAP-SPARC2ZN'; snap = $UR + 'SPARC_ddbe4_ddhflap_lbcedicesum_punet_a0rec_adamw_clip1';         arch = $U + $DDBE_LAP; tr = 'SPARC';    te = 'Zhongnan'; extra = @() },
    @{ tag = 'U-ddbeLAP-ZN2SPARC'; snap = $UR + 'Zhongnan_ddbe4_ddhflap_lbcedicesum_punet_a0rec_adamw_clip1';      arch = $U + $DDBE_LAP; tr = 'Zhongnan'; te = 'SPARC';    extra = @() },
    @{ tag = 'R-ddbeLAP-SPARC2ZN'; snap = $RR + 'SPARC_bdfr2_na_bwlap_lbcedicesum_a0rec_adamw_clip1';             arch = $R + $BDFR_LAP; tr = 'SPARC';    te = 'Zhongnan'; extra = @() },
    @{ tag = 'R-ddbeLAP-ZN2SPARC'; snap = $RR + 'Zhongnan_bdfr2_na_bwlap_lbcedicesum_a0rec_adamw_clip1';          arch = $R + $BDFR_LAP; tr = 'Zhongnan'; te = 'SPARC';    extra = @() },
    @{ tag = 'U-bnBase-ZN2SPARC';  snap = $UR + 'Zhongnan_lbcedicesum_punet_a0rec_adamw_clip1';                    arch = $U;         tr = 'Zhongnan'; te = 'SPARC';    extra = @('--bn_adapt', '1') },
    @{ tag = 'U-bnDDBE-ZN2SPARC';  snap = $UR + 'Zhongnan_ddbe4_ddhflapf_nolf_lbcedicesum_punet_a0rec_adamw_clip1'; arch = $U + $DDBE_LAPF_U; tr = 'Zhongnan'; te = 'SPARC'; extra = @('--bn_adapt', '1') },
    @{ tag = 'R-bnDDBE-SPARC2ZN';  snap = $RR + 'SPARC_bdfr2_na_bwlapf_bwnolf_lbcedicesum_a0rec_adamw_clip1';     arch = $R + $DDBE_LAPF_R; tr = 'SPARC';    te = 'Zhongnan'; extra = @('--bn_adapt', '1') }
)

foreach ($j in $jobs) {
    $sp = Join-Path $root $j.snap
    $case = "logs\queue\cross_center_a0_cases\$($j.tag)_cases.csv"
    Write-Output "[$($j.tag)] start $(Get-Date -Format 'HH:mm:ss')"
    & $py eval_cross_center_a0.py @($j.arch) @($j.extra) --ckpt $sp --train_subset $j.tr --test_subset $j.te --tag $j.tag --out $out --case_out $case 2>&1 |
        Where-Object { $_ -match 'dice=|Error|error|Traceback' } | ForEach-Object { Write-Output "    $_" }
}
Write-Output "probe batch done $(Get-Date -Format 'HH:mm:ss')"
