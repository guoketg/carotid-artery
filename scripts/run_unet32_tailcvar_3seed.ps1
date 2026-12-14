# U-Net base32 的 Tail-CVaR（方法二）3 seed × 2 数据集，init 来自对应 base32 FCCF 基线。
$ErrorActionPreference = "Continue"
$py       = 'E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe'
$root     = 'E:\mkl\code\python_code\carotid-artery'
$modelRoot= 'E:\mkl\code\python_code\model\TU_Carotid224'
$logDir   = Join-Path $root 'logs\queue'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

foreach ($seed in 42, 317, 1029) {
    foreach ($sub in 'SPARC', 'Zhongnan') {
        while (Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -like '*train.py*' }) { Start-Sleep -Seconds 15 }
        $ck = Join-Path $modelRoot ("TU_pretrain_R50-ViT-B_16_skip3_epo100_bs16_lr0.0001_224_s${seed}_${sub}_fgrcsp_lbcedicesum_punet_c32_unet32_fccf_a0rec_adamw_clip1\best_model.pth")
        if (-not (Test-Path $ck)) { Write-Output "[skip] no ckpt $ck"; continue }
        $log = Join-Path $logDir ("u32_tail_${sub}_s${seed}.log")
        Write-Output "[run] U32-Tail $sub s$seed"
        Push-Location $root
        & $py train.py --dataset Carotid --list_dir ./lists/lists_official --recipe a0 `
            --arch unet --unet_style plain --unet_base 32 --batch_size 8 --grad_accum 1 `
            --max_epochs 15 --eval_test_every 0 `
            --fgr 1 --fgr_pos dec --fgr_mode whole --fgr_cross 1 --fgr_band split `
            --loss tailcvar --tc_w_mean 0.5 --tc_w_tail 1.0 --tc_q 0.2 --tc_warmup 4 --tc_ema 0.9 `
            --base_lr 1e-5 --subset $sub --seed $seed --init_ckpt $ck --tag unet32_tailcvar *> $log
        Pop-Location
        Write-Output "[done] U32-Tail $sub s$seed exit=$LASTEXITCODE"
    }
}
Write-Output '[run_unet32_tailcvar_3seed] finished'
