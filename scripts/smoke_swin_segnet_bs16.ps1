# bs16 冒烟：两个新基线各跑 1 epoch，确认显存与吞吐（不训练正式结果）
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root 'venv\Scripts\python.exe'
$env:HF_ENDPOINT = 'https://hf-mirror.com'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'
$common = @('train.py', '--dataset', 'Carotid', '--list_dir', './lists/lists_official',
    '--root_path', 'H:\zc\SPARC\SPARC', '--recipe', 'a0', '--img_size', '224',
    '--num_workers', '1', '--eval_test_every', '0', '--loss', 'bce_dice_sum',
    '--max_epochs', '1', '--batch_size', '16', '--grad_accum', '1',
    '--subset', 'SPARC', '--seed', '42')
foreach ($arch in 'swinunet', 'segnetunet') {
    $log = Join-Path $root ("logs\smoke16c_{0}.log" -f $arch)
    $err = "$log.err"
    $p = Start-Process -FilePath $py -ArgumentList ($common + @('--arch', $arch, '--tag', "smoke16c_$arch")) `
        -WorkingDirectory $root -RedirectStandardOutput $log -RedirectStandardError $err -PassThru -NoNewWindow
    $p.WaitForExit()
    Write-Output ("{0}: exit={1}" -f $arch, $p.ExitCode)
}
Write-Output 'SMOKE DONE'
