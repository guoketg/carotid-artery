# Ar-PlaqSegm1 公开数据集：FGR-Cross split 基线 + 15ep SFT，3 个种子
# 划分：284 train / 32 val（按斑块面积分层）/ 24 test
$ErrorActionPreference = 'Continue'
$py = '.\venv\Scripts\python.exe'
$modelRoot = 'E:\mkl\code\python_code\model\TU_Carotid224'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'

$common = @(
  '--dataset','Carotid','--subset','ArPlaqSegm1','--list_dir','./lists/lists_arplaq',
  '--recipe','a0','--batch_size','8','--grad_accum','1','--eval_test_every','0',
  '--fgr','1','--fgr_pos','dec','--fgr_mode','whole','--fgr_cross','1','--fgr_band','split',
  '--arch','baseline','--vit_layers','0','--allow_legacy_tu','1','--max_epochs','100'
)

foreach ($s in 42, 317, 1029) {
  Write-Output "[arplaq] split seed $s"
  & $py train.py @common --seed $s --tag "ARPLAQ_SPLIT_s$s" 2>&1 |
    Tee-Object -FilePath "logs\queue\arplaq_split_s$s.log"

  $ck = Get-ChildItem $modelRoot -Recurse -Filter best_model.pth -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -like "*ARPLAQ_SPLIT_s$s*" } |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
  if (-not $ck) {
    Write-Output "[arplaq] no checkpoint for seed $s, skip SFT"
    continue
  }
  Write-Output "[arplaq] sft seed $s <- $($ck.FullName)"
  & $py train.py @common --seed $s --max_epochs 15 --base_lr 1e-5 `
    --init_ckpt $ck.FullName --tag "ARPLAQ_SFT_s$s" 2>&1 |
    Tee-Object -FilePath "logs\queue\arplaq_sft_s$s.log"
}

Write-Output '[done] ArPlaq split+SFT 3 seeds finished'
