# SFT 的“仅延长训练（恒定 1e-6）”对照补齐 s317、s1029，形成 3-seed 机制消融。
$ErrorActionPreference = 'Continue'
$py = '.\venv\Scripts\python.exe'
$root = 'E:\mkl\code\python_code\model\TU_Carotid224'

$common = @(
  '--dataset','Carotid','--list_dir','./lists/lists_official','--recipe','a0',
  '--batch_size','4','--grad_accum','2','--max_epochs','15','--eval_test_every','0',
  '--fgr','1','--fgr_pos','dec','--fgr_mode','whole','--fgr_cross','1','--fgr_band','split',
  '--arch','baseline','--vit_layers','0','--allow_legacy_tu','1',
  '--base_lr','1e-6','--sched','const'
)

$zn317   = "$root\TU_pretrain_R50-ViT-B_16_skip3_vitL0_epo100_bs8_lr0.0001_224_s317_Zhongnan_fgrcsp_lbcedicesum_ms3_splitzn_a0rec_adamw_clip1\best_model.pth"
$zn1029  = "$root\TU_pretrain_R50-ViT-B_16_skip3_vitL0_epo100_bs8_lr0.0001_224_s1029_Zhongnan_fgrcsp_lbcedicesum_ms3_splitzn_a0rec_adamw_clip1\best_model.pth"
$sp317   = "$root\TU_pretrain_R50-ViT-B_16_skip3_vitL0_epo100_bs8_lr0.0001_224_s317_SPARC_fgrcsp_lbcedicesum_ms3_split_a0rec_adamw_clip1\best_model.pth"
$sp1029  = "$root\TU_pretrain_R50-ViT-B_16_skip3_vitL0_epo100_bs8_lr0.0001_224_s1029_SPARC_fgrcsp_lbcedicesum_ms3_split_a0rec_adamw_clip1\best_model.pth"

Write-Output '[run] LRCTRL_ZN_s317'
& $py train.py @common --seed 317 --subset Zhongnan --init_ckpt $zn317 --tag sft_lr1e6_ctrl_s317 2>&1 | Tee-Object -FilePath 'logs\queue\lrctrl_zn_s317.log'

Write-Output '[run] LRCTRL_SPARC_s317'
& $py train.py @common --seed 317 --subset SPARC --init_ckpt $sp317 --tag sft_lr1e6_ctrl_s317 2>&1 | Tee-Object -FilePath 'logs\queue\lrctrl_sp_s317.log'

Write-Output '[run] LRCTRL_ZN_s1029'
& $py train.py @common --seed 1029 --subset Zhongnan --init_ckpt $zn1029 --tag sft_lr1e6_ctrl_s1029 2>&1 | Tee-Object -FilePath 'logs\queue\lrctrl_zn_s1029.log'

Write-Output '[run] LRCTRL_SPARC_s1029'
& $py train.py @common --seed 1029 --subset SPARC --init_ckpt $sp1029 --tag sft_lr1e6_ctrl_s1029 2>&1 | Tee-Object -FilePath 'logs\queue\lrctrl_sp_s1029.log'

Write-Output '[done] SFT lr-control seed arms finished'
