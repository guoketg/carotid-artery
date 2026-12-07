# U-Net 分阶段微调的 plain 对照（2026-12-06）。
# 与 TCV-FT-UNET-{SPARC,ZN} 完全同配置，只去掉 --loss tailcvar，
# 用于判断 U-Net 上的提升来自“第二阶段全量微调”还是尾部项。
$ErrorActionPreference = 'Continue'
$py = '.\venv\Scripts\python.exe'

$common = @(
  '--dataset','Carotid','--list_dir','./lists/lists_official','--recipe','a0','--seed','42',
  '--batch_size','8','--grad_accum','1','--max_epochs','15','--eval_test_every','0',
  '--arch','unet','--unet_style','res','--unet_base','64',
  '--fgr','1','--fgr_pos','dec','--fgr_mode','whole','--fgr_cross','1','--fgr_band','split',
  '--base_lr','1e-5'
)

$zn = 'E:\mkl\code\python_code\model\TU_Carotid224\TU_pretrain_R50-ViT-B_16_skip3_epo100_bs8_lr0.0001_224_s42_Zhongnan_fgrcsp_lbcedicesum_unet_full_sdfres_ctrl_zn_a0rec_adamw_clip1\best_model.pth'
$sp = 'E:\mkl\code\python_code\model\TU_Carotid224\TU_pretrain_R50-ViT-B_16_skip3_epo100_bs8_lr0.0001_224_s42_SPARC_fgrcsp_lbcedicesum_unet_full_sdfres_ctrl_sparc_a0rec_adamw_clip1\best_model.pth'

Write-Output '[run] UNET_PLAIN_FT_SPARC'
& $py train.py @common --subset SPARC --init_ckpt $sp --tag unet_plain_ft_sparc 2>&1 | Tee-Object -FilePath 'logs\queue\unet_plain_ft_sparc.log'

Write-Output '[run] UNET_PLAIN_FT_ZN'
& $py train.py @common --subset Zhongnan --init_ckpt $zn --tag unet_plain_ft_zn 2>&1 | Tee-Object -FilePath 'logs\queue\unet_plain_ft_zn.log'

Write-Output '[done] U-Net plain fine-tune controls finished'
