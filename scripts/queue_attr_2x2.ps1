# 关键配置定位 v2（2026-12-07）：
# 已知：新协议 + plain + SGD 0.01/200ep = 89.03（sgd_punet_sparc_e200_20261125），
#       所以“优化器单独”不是 86.5 的原因。
# 仍未测的关键格：ResUNet(res) + SGD + a0（R_S）。若它≈86.5，则关键配置是
# “旧残差 U-Net × SGD”这个组合；若仍≈89，则下一轮把 legacy 预处理放到这个宿主上。
# 顺序：R_S 先跑，尽早拿到判定；其余三臂作为同队列对照。
$ErrorActionPreference = 'Continue'
$py = '.\venv\Scripts\python.exe'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'

$marker = 'logs\queue\queue_run_20261207_1039.log'
$deadline = (Get-Date).AddHours(3)
while ((Get-Date) -lt $deadline) {
  $done = Select-String -Path $marker -Pattern '\[done\] U-Net SFT' -Quiet -ErrorAction SilentlyContinue
  if ($done) { break }
  Start-Sleep -Seconds 60
}
Write-Output '[attr3] U-Net queue finished (or timeout), start arch x optim 2x2'

$common = @(
  '--dataset','Carotid','--list_dir','./lists/lists_official','--subset','SPARC',
  '--seed','42','--img_size','224','--num_workers','1',
  '--recipe','a0','--batch_size','8','--grad_accum','1',
  '--arch','unet','--unet_style','plain','--unet_base','64'
)
$sgd = @('--optim','sgd','--base_lr','0.01','--wd','0','--sched','poly','--clip_grad','0','--max_epochs','200')

# 1) 关键格：res + SGD + a0（旧协议里 86.5 的架构；新协议其余项全部保留）
& $py train.py @common @sgd --unet_style res --tag ATTR3_R_S 2>&1 | Tee-Object -FilePath 'logs\queue\attr3_r_s.log'

# 2) 架构对照：res + AdamW + a0（历史 89.66）
& $py train.py @common --unet_style res --tag ATTR3_R_A 2>&1 | Tee-Object -FilePath 'logs\queue\attr3_r_a.log'

# 3) 优化器对照：plain + SGD + a0（历史 89.03，本队列内复核）
& $py train.py @common @sgd --tag ATTR3_P_S 2>&1 | Tee-Object -FilePath 'logs\queue\attr3_p_s.log'

# 4) 现行基线：plain + AdamW + a0（88.8）
& $py train.py @common --tag ATTR3_P_A 2>&1 | Tee-Object -FilePath 'logs\queue\attr3_p_a.log'

Write-Output '[done] arch x optim 2x2 finished'
