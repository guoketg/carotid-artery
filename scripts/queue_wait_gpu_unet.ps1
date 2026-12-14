# 单进程 GPU 约束（2026-12-06 深夜）：
# 旧 SYSTEM 归因任务还在跑，等它释放显存后，再顺序执行 U-Net SFT 的 4 个种子臂。
# 脚本名以 queue_ 开头，旧 supervisor 会把它识别为 legacy queue，从而不再启动新的归因任务。
$ErrorActionPreference = 'Continue'
$py = '.\venv\Scripts\python.exe'
$root = 'E:\mkl\code\python_code\model\TU_Carotid224'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'

# ---- 等 GPU 空闲（连续 3 次 < 1500 MiB），最多 6 小时
$ok = 0
$deadline = (Get-Date).AddHours(6)
while ((Get-Date) -lt $deadline) {
  $u = (& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
  $u = "$u".Trim()
  if ($u -match '^\d+$' -and [int]$u -lt 1500) { $ok++ } else { $ok = 0 }
  Write-Output ("[wait] gpu_used=$u MiB streak=$ok")
  if ($ok -ge 3) { break }
  Start-Sleep -Seconds 60
}
Write-Output '[wait] gpu free, start U-Net SFT seeds'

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
