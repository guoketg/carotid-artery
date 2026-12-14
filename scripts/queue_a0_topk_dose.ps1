# RHD topk 剂量 / 时程 / 形状 八臂（2026-11-30，用户三点要求）
#
# 用户原话：①「权重可能设置的比较小，或者说开始要小，后面大，这更合理」
#           ②「最远端会产生很大的梯度，你也先做一个对比」
#           ③「在 SPARC 上也要验证」
#
# 立项依据（scripts/probe_topk_grad.py，ZN 基线 checkpoint，8 批 × bs4，k=64，零训练）：
#   shape    L_term    rho    top1占||g||²  top8占比   max|g|      20%份额所需 w
#   linear   0.8994   16.87      2.0%       15.3%    1.53e-3        0.01186
#   sqrt     0.7761   10.94      1.5%       11.3%    8.53e-4        0.01829
#   log      0.5252    8.21      1.7%       13.1%    6.78e-4        0.02436
#   cap      0.7614   11.99      1.7%       12.9%    9.38e-4        0.01668
#   unit     0.8369    9.96      0.6%        4.6%    4.88e-4        0.02007
#
#   梯度悬殊的来源拆解（入选像素内部极差比，16 组平均）：
#     距离本身 21.1 倍（入选距离 2.9~45.1 px）；softmax 导数 105.4 倍；乘积 173.0 倍。
#   ⇒ 远端梯度大主因是**置信度**不是距离：不确定的远端错误梯度大、自信的远端错误梯度小，
#     方向上恰恰是「可修复的错误优先」，不是缺陷。且单点只占 2% 能量，无单像素主导。
#     所以形状臂是**消融**（把「选谁」与「罚多重」拆开归因），不是救火。
#
# 八臂设计（k 一律 64，只动一个变量）：
#   dose3x : const w=0.036（=当前 0.012 的 3 倍）        → 验「剂量不够」
#   sched  : linear 0 → 0.036，frac 0.7                  → 验「起始小末段大」
#            与 dose3x 末端同剂量，两臂相减 = 纯时程效应（单变量）
#   unit   : 入选后等权 w=0.020（纯 OHEM）                → 增益来自「选最远」还是「按距离加权」？
#   sqrt   : 次线性 w=0.018                             → 压远端梯度的实用折中
#   每档 ZN / SPARC 各一臂（用户③）。
#
# 参照（a0，seed 42，100 ep，best-val，Dice/ASSD/HD）：
#   R50×ZN    基线 91.734/0.13038/0.5600；topk-k64 w0.012 91.96/0.125/0.53
#   R50×SPARC 基线 90.517/0.14392/0.6871；topk-k64 w0.012 90.32/0.146/0.69
#
# 判定（跑前定死）：
#   ① 主判：ΔDice ≥ +0.5 且 ΔHD ≤ −0.1 mm → 开 3 seed(42/317/1029)。
#   ② 时程判据：sched 优于 dose3x 才支持「课程式加权」；若两者相当，时程不是有效变量。
#   ③ 机制判据：unit ≈ linear 说明增益来自「选最远 k 个」，距离加权可去掉（论文里更简洁）；
#      unit 明显差于 linear 才说明距离加权本身有贡献。
#   ④ 护栏：HD 变差即判负。SPARC 若八臂全负，如实记「该库对尾部损失不敏感」，不调参凑正。
#
# 用法：powershell -ExecutionPolicy Bypass -File scripts\queue_a0_topk_dose.ps1 -DryRun
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
Add-Type -Namespace Win32 -Name PowerTopkDose -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
"@
[Win32.PowerTopkDose]::SetThreadExecutionState([uint32]"0x80000000" -bor [uint32]1) | Out-Null

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 13

$statusPath = Join-Path $logDir "queue_a0_topk_dose_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}

$r50 = @("--arch", "baseline", "--vit_layers", "0")
function Common([string]$subset) {
    @("train.py", "--dataset", "Carotid",
      "--list_dir", "./lists/lists_official",
      "--recipe", "a0",
      "--seed", "42", "--batch_size", "8", "--grad_accum", "1",
      "--max_epochs", "100", "--eval_test_every", "0",
      "--subset", $subset) + $r50 + @(
      "--loss", "rhd", "--rhd_base", "bce_dice_sum", "--rhd_term", "sym",
      "--rhd_profile", "topk", "--rhd_topk_scale", "16", "--rhd_topk", "64")
}

$dose  = @("--rhd_w", "0.036")
$sched = @("--rhd_w", "0.012", "--rhd_sched", "linear",
           "--rhd_w0", "0", "--rhd_w1", "0.036",
           "--rhd_ramp_start", "0", "--rhd_ramp_frac", "0.7")
$unit  = @("--rhd_w", "0.020", "--rhd_topk_shape", "unit")
$sqrt  = @("--rhd_w", "0.018", "--rhd_topk_shape", "sqrt")

$jobs = @(
    @{ n = "1"; name = "R50DC-ZN-dose3x";    args = (Common "Zhongnan") + $dose },
    @{ n = "2"; name = "R50DC-SPARC-dose3x"; args = (Common "SPARC")    + $dose },
    @{ n = "3"; name = "R50DC-ZN-sched";     args = (Common "Zhongnan") + $sched },
    @{ n = "4"; name = "R50DC-SPARC-sched";  args = (Common "SPARC")    + $sched },
    @{ n = "5"; name = "R50DC-ZN-unit";      args = (Common "Zhongnan") + $unit },
    @{ n = "6"; name = "R50DC-SPARC-unit";   args = (Common "SPARC")    + $unit },
    @{ n = "7"; name = "R50DC-ZN-sqrt";      args = (Common "Zhongnan") + $sqrt },
    @{ n = "8"; name = "R50DC-SPARC-sqrt";   args = (Common "SPARC")    + $sqrt }
)

foreach ($job in $jobs) {
    if ($Only -and ($Only -split '[,;\s]+') -notcontains $job.n) { continue }
    while (-not $DryRun -and ((Get-TrainingProcess) -or (Get-OtherQueue))) {
        Write-Host "[$($job.name)] busy, waiting 60s... blocked by: $(Get-BlockReason)"
        Start-Sleep -Seconds 60
    }
    Write-Host "[$($job.name)] $Python $($job.args -join ' ')"
    if ($DryRun) { continue }
    if (-not (Wait-GpuQuiet -QuietSec 10)) {
        Write-Host "[$($job.name)] GPU 未静默，回到等待"
        continue
    }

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
Write-Host "[topk-dose] queue finished"