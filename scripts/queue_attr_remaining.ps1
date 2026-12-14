# 归因 2x2 的剩余三臂（R_S 已在 queue_attr_rs_v2.ps1 里跑完）
$ErrorActionPreference = 'Continue'
$py = '.\venv\Scripts\python.exe'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'
Write-Output '[jobs] ATTR3_R_A -> ATTR3_P_S -> ATTR3_P_A'

$common = @(
  '--dataset','Carotid','--list_dir','./lists/lists_official','--subset','SPARC',
  '--seed','42','--img_size','224','--num_workers','1',
  '--recipe','a0','--batch_size','8','--grad_accum','1',
  '--arch','unet','--unet_style','plain','--unet_base','64'
)
$sgd = @('--optim','sgd','--base_lr','0.01','--wd','0','--sched','poly','--clip_grad','0','--max_epochs','200')

& $py train.py @common --unet_style res --tag ATTR3_R_A 2>&1 | Tee-Object -FilePath 'logs\queue\attr3_r_a.log'
& $py train.py @common @sgd --tag ATTR3_P_S 2>&1 | Tee-Object -FilePath 'logs\queue\attr3_p_s.log'
& $py train.py @common --tag ATTR3_P_A 2>&1 | Tee-Object -FilePath 'logs\queue\attr3_p_a.log'

Write-Output '[done] remaining attribution arms finished'
