# 关键配置定位 v3（2026-12-07 11:30）
# 旧脚本被系统缓存成旧顺序，改用新文件名强制重新读取。
# 顺序：R_S（关键格）→ R_A（架构对照）→ P_S（优化器对照）→ P_A（基线）。
$ErrorActionPreference = 'Continue'
$py = '.\venv\Scripts\python.exe'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'
Write-Output '[jobs] ATTR3_R_S -> ATTR3_R_A -> ATTR3_P_S -> ATTR3_P_A'

$common = @(
  '--dataset','Carotid','--list_dir','./lists/lists_official','--subset','SPARC',
  '--seed','42','--img_size','224','--num_workers','1',
  '--recipe','a0','--batch_size','8','--grad_accum','1',
  '--arch','unet','--unet_style','plain','--unet_base','64'
)
$sgd = @('--optim','sgd','--base_lr','0.01','--wd','0','--sched','poly','--clip_grad','0','--max_epochs','200')

# 1) 关键格：res + SGD + a0
& $py train.py @common @sgd --unet_style res --tag ATTR3_R_S 2>&1 | Tee-Object -FilePath 'logs\queue\attr3_r_s.log'

# 2) 架构对照：res + AdamW + a0
& $py train.py @common --unet_style res --tag ATTR3_R_A 2>&1 | Tee-Object -FilePath 'logs\queue\attr3_r_a.log'

# 3) 优化器对照：plain + SGD + a0
& $py train.py @common @sgd --tag ATTR3_P_S 2>&1 | Tee-Object -FilePath 'logs\queue\attr3_p_s.log'

# 4) 现行基线：plain + AdamW + a0
& $py train.py @common --tag ATTR3_P_A 2>&1 | Tee-Object -FilePath 'logs\queue\attr3_p_a.log'

Write-Output '[done] arch x optim 2x2 finished'
