# SFT 的“仅延长训练”对照：同样 15 epoch，但不重启学习率（恒定 1e-6）。
# 若该臂不涨而 SFT(lr 重启到 1e-5) 涨，说明增益来自二次收敛阶段而非单纯多训。
$ErrorActionPreference = 'Continue'
$py = '.\venv\Scripts\python.exe'
$root = 'E:\mkl\code\python_code\model\TU_Carotid224'

$common = @(
  '--dataset','Carotid','--list_dir','./lists/lists_official','--recipe','a0','--seed','42',
  '--batch_size','4','--grad_accum','2','--max_epochs','15','--eval_test_every','0',
  '--fgr','1','--fgr_pos','dec','--fgr_mode','whole','--fgr_cross','1','--fgr_band','split',
  '--arch','baseline','--vit_layers','0','--allow_legacy_tu','1',
  '--base_lr','1e-6','--sched','const'
)

$zn = "$root\TU_pretrain_R50-ViT-B_16_skip3_vitL0_epo100_bs8_lr0.0001_224_s42_Zhongnan_fgrcsp_lbcedicesum_p0_a0rec_adamw_clip1\best_model.pth"
$sp = "$root\TU_pretrain_R50-ViT-B_16_skip3_vitL0_epo100_bs8_lr0.0001_224_s42_SPARC_fgrcsp_lbcedicesum_p0_a0rec_adamw_clip1\best_model.pth"

Write-Output '[run] SFT_LR1E6_CTRL_ZN'
& $py train.py @common --subset Zhongnan --init_ckpt $zn --tag sft_lr1e6_ctrl 2>&1 | Tee-Object -FilePath 'logs\queue\sft_lr1e6_zn.log'

Write-Output '[run] SFT_LR1E6_CTRL_SPARC'
& $py train.py @common --subset SPARC --init_ckpt $sp --tag sft_lr1e6_ctrl 2>&1 | Tee-Object -FilePath 'logs\queue\sft_lr1e6_sp.log'

Write-Output '[done] SFT lr-control arms finished'
