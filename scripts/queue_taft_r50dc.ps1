# TAFT A/B on the correct R50DC split baseline (2026-12-06).
# 6 sequential arms: {ZN, SPARC} x {A: hard+replay, B: A+Tail-CVaR, PLAIN: 全量 5ep}.
# 难例来自正确 split 基线在训练集上的逐病例 HD（top-10%），回放为其余 20%。
$ErrorActionPreference = 'Continue'
$py = '.\venv\Scripts\python.exe'

$common = @(
  '--dataset','Carotid','--recipe','a0','--seed','42',
  '--batch_size','4','--grad_accum','2','--max_epochs','5','--eval_test_every','0',
  '--fgr','1','--fgr_pos','dec','--fgr_mode','whole','--fgr_cross','1','--fgr_band','split',
  '--arch','baseline','--vit_layers','0','--allow_legacy_tu','1',
  '--base_lr','5e-6'
)

$tail = @(
  '--loss','tailcvar',
  '--tc_w_mean','0.1','--tc_w_tail','0.2','--tc_q','0.2',
  '--tc_ema','0.9','--tc_warmup','0','--tc_iters','6','--tc_profile','mean'
)

$zn = 'E:\mkl\code\python_code\model\TU_Carotid224\TU_pretrain_R50-ViT-B_16_skip3_vitL0_epo100_bs8_lr0.0001_224_s42_Zhongnan_fgrcsp_lbcedicesum_p0_a0rec_adamw_clip1\best_model.pth'
$sp = 'E:\mkl\code\python_code\model\TU_Carotid224\TU_pretrain_R50-ViT-B_16_skip3_vitL0_epo100_bs8_lr0.0001_224_s42_SPARC_fgrcsp_lbcedicesum_p0_a0rec_adamw_clip1\best_model.pth'

Write-Output '[run] TAFT_ZN_A (hard+replay, BCE+Dice)'
& $py train.py @common --subset Zhongnan --list_dir ./lists/lists_taft_zn_r50dc --init_ckpt $zn --tag taft_r50dc_zn_a 2>&1 | Tee-Object -FilePath 'logs\queue\taft_r50dc_zn_a.log'

Write-Output '[run] TAFT_ZN_B (hard+replay + Tail-CVaR)'
& $py train.py @common @tail --subset Zhongnan --list_dir ./lists/lists_taft_zn_r50dc --init_ckpt $zn --tag taft_r50dc_zn_b 2>&1 | Tee-Object -FilePath 'logs\queue\taft_r50dc_zn_b.log'

Write-Output '[run] TAFT_ZN_PLAIN (full train, BCE+Dice)'
& $py train.py @common --subset Zhongnan --list_dir ./lists/lists_official --init_ckpt $zn --tag taft_r50dc_zn_plain 2>&1 | Tee-Object -FilePath 'logs\queue\taft_r50dc_zn_plain.log'

Write-Output '[run] TAFT_SPARC_A (hard+replay, BCE+Dice)'
& $py train.py @common --subset SPARC --list_dir ./lists/lists_taft_sp_r50dc --init_ckpt $sp --tag taft_r50dc_sp_a 2>&1 | Tee-Object -FilePath 'logs\queue\taft_r50dc_sp_a.log'

Write-Output '[run] TAFT_SPARC_B (hard+replay + Tail-CVaR)'
& $py train.py @common @tail --subset SPARC --list_dir ./lists/lists_taft_sp_r50dc --init_ckpt $sp --tag taft_r50dc_sp_b 2>&1 | Tee-Object -FilePath 'logs\queue\taft_r50dc_sp_b.log'

Write-Output '[run] TAFT_SPARC_PLAIN (full train, BCE+Dice)'
& $py train.py @common --subset SPARC --list_dir ./lists/lists_official --init_ckpt $sp --tag taft_r50dc_sp_plain 2>&1 | Tee-Object -FilePath 'logs\queue\taft_r50dc_sp_plain.log'

Write-Output '[done] TAFT R50DC 6 arms finished'
