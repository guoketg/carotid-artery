$ErrorActionPreference = 'Continue'
$py = '.\venv\Scripts\python.exe'

$common = @(
  '--dataset','Carotid',
  '--list_dir','./lists/lists_official',
  '--recipe','a0',
  '--seed','42',
  '--batch_size','4',
  '--grad_accum','2',
  '--max_epochs','15',
  '--eval_test_every','0',
  '--fgr','1',
  '--fgr_pos','dec',
  '--fgr_mode','whole',
  '--fgr_cross','1',
  '--fgr_band','split',
  '--arch','baseline',
  '--vit_layers','0',
  '--allow_legacy_tu','1',
  '--base_lr','1e-5'
)

$tc = @(
  '--loss','tailcvar',
  '--tc_w_mean','0.1',
  '--tc_w_tail','0.5',
  '--tc_q','0.2',
  '--tc_ema','0.9',
  '--tc_warmup','0',
  '--tc_iters','16',
  '--tc_profile','softmax',
  '--tc_alpha','2.0'
)

$zn = 'E:\mkl\code\python_code\model\checkpoints\R50DC_ZN_split_100ep_best.pth'
$sparc = 'E:\mkl\code\python_code\model\checkpoints\R50DC_SPARC_split_100ep_best.pth'

Write-Output '[run] R50DC_ZN_FT_PLAIN'
& $py train.py @common --subset Zhongnan --loss bce_dice_sum --init_ckpt $zn --tag R50DC_ZN_FT_PLAIN 2>&1 | Tee-Object -FilePath 'logs\queue\r50dc_zn_ft_plain.log'

Write-Output '[run] R50DC_SPARC_FT_TC'
& $py train.py @common --subset SPARC @tc --init_ckpt $sparc --tag R50DC_SPARC_FT_TC 2>&1 | Tee-Object -FilePath 'logs\queue\r50dc_sparc_ft_tc.log'

Write-Output '[run] R50DC_SPARC_FT_PLAIN'
& $py train.py @common --subset SPARC --loss bce_dice_sum --init_ckpt $sparc --tag R50DC_SPARC_FT_PLAIN 2>&1 | Tee-Object -FilePath 'logs\queue\r50dc_sparc_ft_plain.log'

Write-Output '[done] R50DC remaining arms finished'
