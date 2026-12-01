# PlainUNet 上的 SGD 口径补测（2026-11-24 用户指示，只留 SPARC 两条）
#
# 用户判断：U-Net 上"SGD 明显没学好、epoch 100 可能不够"。AdamW 侧已有现成读数，
# 不再重跑，只补 SGD 两条：
#   arm 1：SGD 1e-2 + poly + 100 ep，SPARC   —— 与 a0 基线（AdamW 1e-4 cosine 100 ep，89.20）只差优化器
#   arm 2：SGD 1e-2 + poly + 200 ep，SPARC   —— 与 arm 1 只差 epoch
# 判读链：SGD100 vs AdamW100 分离"优化器"；SGD200 vs SGD100 分离"epoch 够不够"。
#
# 结构必须与 a0 基线一致，所以本批**不挂边缘支、不挂距离项**：
#   a0 基线 89.20 / 0.166 / HD 0.82 是 PlainUNet(28.95M)、无 edge_dec、bce_dice_sum。
#   若这里带 --edge_branch 1（+10.10M 参数）或 dtpen，就又把结构变量混进来了，
#   与 89.20 无法一比一比较。边缘支 + 距离项那条线另开（脚本里 $cfg 保留，改回两行即可）。
#
# 其余口径沿用 a0（train.py:520 只做缺省填充，命令行显式项优先）：
#   lists_official + a0_prep 1 + bce_dice_sum + select_val 1 + seed 42 + bs8 ga1。
#   SGD 臂显式给 --optim sgd --base_lr 0.01 --wd 1e-4 --sched poly --clip_grad 0。
#   --clip_grad 0 = 不裁剪（trainer.py:738-742 是 if clip_norm > 0 才裁），与项目历次 SGD 口径一致；
#   a0 的 clip 1.0 在 lr 0.01 下会压住早期更新，不能照搬。
#
# OOM 自动回退 bs4+ga2（等效 8），status.csv 里带 @bs4。
# 汇报口径：只给 Dice / ASSD / HD 绝对值，不展示 Δ。
#
# 用法：
#   powershell -ExecutionPolicy Bypass -File scripts\queue_c2d_edge_dist.ps1 -DryRun
#   powershell -ExecutionPolicy Bypass -File scripts\queue_c2d_edge_dist.ps1
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 3

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$statusPath = Join-Path $logDir "queue_c2d_edge_dist_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

function Set-BsGa([string[]]$a, [string]$bs, [string]$ga) {
    # 只改 --batch_size / --grad_accum 紧随其后的那个值，不碰其它以 1/8 结尾的参数
    $out = @($a)
    for ($i = 0; $i -lt $out.Count - 1; $i++) {
        if ($out[$i] -eq "--batch_size") { $out[$i + 1] = $bs }
        elseif ($out[$i] -eq "--grad_accum") { $out[$i + 1] = $ga }
    }
    return , $out
}

$common = @("train.py", "--dataset", "Carotid",
            "--list_dir", "./lists/lists_official",
            "--recipe", "a0",
            "--seed", "42", "--batch_size", "8", "--grad_accum", "1",
            "--eval_test_every", "0")
# 与 a0 基线同结构：PlainUNet base64，无边缘支（边缘支+距离项见下方注释，另开）
$unet = @("--arch", "unet", "--unet_style", "plain", "--unet_base", "64")
# 边缘支 + dtpen（本批关闭；要重启边缘线时把 $cfg 拼回 args 即可）
$cfg = @("--edge_branch", "1", "--edge_branch_w", "1.0", "--edge_kernel", "3",
         "--edge_dist_mode", "dtpen", "--edge_dist_w", "0.3", "--edge_dist_sigma", "2.0")
$sgd = @("--optim", "sgd", "--base_lr", "0.01", "--wd", "1e-4",
         "--sched", "poly", "--clip_grad", "0", "--subset", "SPARC")

$jobs = @(
    @{ n = "1"; name = "SGD-PUNET-SPARC-E100"; args = $common + $unet + $sgd + @("--max_epochs", "100") },
    @{ n = "2"; name = "SGD-PUNET-SPARC-E200"; args = $common + $unet + $sgd + @("--max_epochs", "200") }
)

foreach ($job in $jobs) {
    if ($Only -and ($Only -split '[,;\s]+') -notcontains $job.n) { continue }
    while (-not $DryRun -and ((Get-TrainingProcess) -or (Get-OtherQueue))) {
        Write-Host "[$($job.name)] busy, waiting 60s... blocked by: $(Get-BlockReason)"
        Start-Sleep -Seconds 60
    }
    # 启前静默确认：Enter-LaunchLock 只互斥「启动瞬间」，管不住「另一个队在我判断之后 1 s 内起了 trainer」。
    # 2026-11-24 19:14 就是这样并行起来的（两个 trainer 同卡、10.9/12 GB）。这里要求连续 10 s 无 trainer。
    if (-not $DryRun) {
        while (-not (Wait-GpuQuiet -QuietSec 10)) {
            Write-Host "[$($job.name)] gpu not quiet (train.py reappeared), retry in 30s"
            Start-Sleep -Seconds 30
        }
    }
    Write-Host "[$($job.name)] $Python $($job.args -join ' ')"
    if ($DryRun) { continue }

    $lock = Enter-LaunchLock
    $safe = ($job.name -replace '-', '_').ToLower()
    $ts = Get-Date -Format "yyyyMMdd_HHmmss"
    $jobLog = Join-Path $logDir "${safe}_$ts.log"
    $start = Get-Date
    Push-Location $Root
    & $Python @($job.args) *> $jobLog
    $code = $LASTEXITCODE
    Pop-Location

    if ($code -ne 0 -and (Select-String -Path $jobLog -Pattern "out of memory" -Quiet)) {
        Write-Host "[$($job.name)] OOM，回退 bs4+ga2 重跑"
        $retry = Set-BsGa $job.args "4" "2"
        $jobLog2 = Join-Path $logDir "${safe}_bs4_$ts.log"
        & $Python @retry *> $jobLog2
        $code = $LASTEXITCODE
        $jobLog = $jobLog2
        $safe = "${safe}@bs4"
    }

    $end = Get-Date
    Exit-LaunchLock -LockPath $lock
    $minutes = [math]::Round(($end - $start).TotalMinutes, 1)
    "$($safe),$start,$end,$minutes,$code,$jobLog" |
        Out-File -FilePath $statusPath -Append -Encoding utf8
    Write-Host "[$($job.name)] end exit=$code ${minutes}min"
}
Write-Host "[sgd_punet] queue finished"
