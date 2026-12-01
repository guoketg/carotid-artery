# 三项「文献族」附加损失六臂（2026-11-28，用户指令「你先尝试一下你说的这些方案」）
#
# 为什么是这三项（而不是再扫一次 RHD 的权重/窗口）：
#   R50 上 32 条损失 run 全负，其中由「逐像素重新加权」驱动的（focal / 边界带 /
#   CVaR / 距离图 / Boundary）占绝大多数。它们的共同点是只改「谁被罚得更重」，
#   梯度方向与主损失（BCE+Dice）高度共线（cos(g_tail,g_main)=0.64），因此在
#   预训练 R50 上叠不出新信息。下面三项各自换了作用对象：
#     ① Poly-1        ε·(1−p_t)            改置信度分布本身（PolyLoss 在 ImageNet-21K
#                                            预训练 EfficientNetV2 上仍 +0.6）
#     ② 软周长匹配    ((P̂−P_gt)/P_gt)^2     改形状整体量（周长），不留逐点位移口径
#     ③ 边缘梯度对齐  1−|cos(∇p,∇I)|         引入图像自身的梯度方向当监督信号，
#                                            与本项目诊断（39/40 难例 = 强边上贴错位置）直接对位
#
# 六臂 = {SPARC, Zhongnan} × {poly1, perim, egr}，先跑 Zhongnan（模块侧正读数都在这一格）。
# 口径 --recipe a0 / R50+DecoderCup(--arch baseline --vit_layers 0) / seed 42 / 100 ep。
# 参照：A0 基线 90.517/0.14392/0.6871（SPARC）、91.734/0.13038/0.5600（ZN）。
# 判词（单 seed 只作筛选）：Dice ≥ +0.5 且 HD ≤ −0.1 对基线；过线才开 3 seed 42/317/1029。
#
# 初始权重按「附加项 ≈ 主损失（约 1.4）的 10~15%」取：ε=0.5、perim_w=0.2、edge_grad_w=0.3。
# 三项都走 --tag 分目录（_poly1 / _perim / _egr），不与 A0 基线目录混。
#
# 排位：p=9（当前空号），排在 U-Net FGR-Cross 四臂（p=1）之后接卡。
#
# 用法：powershell -ExecutionPolicy Bypass -File scripts\queue_lit_loss.ps1 -DryRun
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
Add-Type -Namespace Win32 -Name PowerLit -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
"@
[Win32.PowerLit]::SetThreadExecutionState([uint32]"0x80000000" -bor [uint32]1) | Out-Null

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 9

$statusPath = Join-Path $logDir "queue_lit_loss_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}

$r50 = @("--arch", "baseline", "--vit_layers", "0")
function Common() {
    @("train.py", "--dataset", "Carotid",
      "--list_dir", "./lists/lists_official",
      "--recipe", "a0",
      "--seed", "42", "--batch_size", "8", "--grad_accum", "1",
      "--max_epochs", "100", "--eval_test_every", "0")
}

$jobs = @(
    @{ n = "1"; name = "R50DC-ZN-poly1";  args = (Common) + $r50 + @("--subset", "Zhongnan", "--poly_eps", "0.5", "--tag", "poly1") },
    @{ n = "2"; name = "R50DC-ZN-perim";  args = (Common) + $r50 + @("--subset", "Zhongnan", "--perim_w", "0.2", "--tag", "perim") },
    @{ n = "3"; name = "R50DC-ZN-egr";    args = (Common) + $r50 + @("--subset", "Zhongnan", "--edge_grad_w", "0.3", "--tag", "egr") },
    @{ n = "4"; name = "R50DC-SPARC-poly1"; args = (Common) + $r50 + @("--subset", "SPARC", "--poly_eps", "0.5", "--tag", "poly1") },
    @{ n = "5"; name = "R50DC-SPARC-perim"; args = (Common) + $r50 + @("--subset", "SPARC", "--perim_w", "0.2", "--tag", "perim") },
    @{ n = "6"; name = "R50DC-SPARC-egr";   args = (Common) + $r50 + @("--subset", "SPARC", "--edge_grad_w", "0.3", "--tag", "egr") }
)

foreach ($job in $jobs) {
    if ($Only -and ($Only -split '[,;\s]+') -notcontains $job.n) { continue }
    while (-not $DryRun -and ((Get-TrainingProcess) -or (Get-OtherQueue))) {
        Write-Host "[$($job.name)] busy, waiting 60s... blocked by: $(Get-BlockReason)"
        Start-Sleep -Seconds 60
    }
    Write-Host "[$($job.name)] $Python $($job.args -join ' ')"
    if ($DryRun) { continue }

    $lock = Enter-LaunchLock
    $ts = Get-Date -Format "yyyyMMdd_HHmmss"
    $safe = ($job.name -replace '-', '_').ToLower()
    $jobLog = Join-Path $logDir "${safe}_$ts.log"
    $start = Get-Date
    Push-Location $Root
    & $Python @($job.args) *> $jobLog
    $code = $LASTEXITCODE
    Pop-Location
    $end = Get-Date
    Exit-LaunchLock -LockPath $lock
    $minutes = [math]::Round(($end - $start).TotalMinutes, 1)
    "$($job.name),$start,$end,$minutes,$code,$jobLog" |
        Out-File -FilePath $statusPath -Append -Encoding utf8
    Write-Host "[$($job.name)] end exit=$code ${minutes}min"
    if ($code -ne 0) { Write-Host "[stop] $($job.name) 非零退出，队列停止，请看 $jobLog"; break }
}
Write-Host "[lit_loss] queue finished"
