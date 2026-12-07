# U-Net 上 SFT 的种子验证：backbone 固定为现成的 split(s42)，
# 补 s317、s1029 两个微调种子，凑齐 3 个微调种子的均值±std。
$ErrorActionPreference = 'Continue'
$py = '.\venv\Scripts\python.exe'
$root = 'E:\mkl\code\python_code\model\TU_Carotid224'

$common = @(
  '--dataset','Carotid','--list_dir','./lists/lists_official','--recipe','a0',
  '--batch_size','8','--grad_accum','1','--max_epochs','15','--eval_test_every','0',
  '--arch','unet','--unet_style','res','--unet_base','64',
  '--fgr','1','--fgr_pos','dec','--fgr_mode','whole','--fgr_cross','1','--fgr_band','split',
  '--base_lr','1e-5'
)

$zn = "$root\TU_pretrain_R50-ViT-B_16_skip3_epo100_bs8_lr0.0001_224_s42_Zhongnan_fgrcsp_lbcedicesum_unet_full_sdfres_ctrl_zn_a0rec_adamw_clip1\best_model.pth"
$sp = "$root\TU_pretrain_R50-ViT-B_16_skip3_epo100_bs8_lr0.0001_224_s42_SPARC_fgrcsp_lbcedicesum_unet_full_sdfres_ctrl_sparc_a0rec_adamw_clip1\best_model.pth"

Write-Output '[run] UNET_SFT_SPARC_s317'
& $py train.py @common --seed 317 --subset SPARC --init_ckpt $sp --tag unet_sft_s317 2>&1 | Tee-Object -FilePath 'logs\queue\unet_sft_sp_s317.log'

Write-Output '[run] UNET_SFT_ZN_s317'
& $py train.py @common --seed 317 --subset Zhongnan --init_ckpt $zn --tag unet_sft_s317 2>&1 | Tee-Object -FilePath 'logs\queue\unet_sft_zn_s317.log'

Write-Output '[run] UNET_SFT_SPARC_s1029'
& $py train.py @common --seed 1029 --subset SPARC --init_ckpt $sp --tag unet_sft_s1029 2>&1 | Tee-Object -FilePath 'logs\queue\unet_sft_sp_s1029.log'

Write-Output '[run] UNET_SFT_ZN_s1029'
& $py train.py @common --seed 1029 --subset Zhongnan --init_ckpt $zn --tag unet_sft_s1029 2>&1 | Tee-Object -FilePath 'logs\queue\unet_sft_zn_s1029.log'

Write-Output '[done] U-Net SFT seed arms finished'
