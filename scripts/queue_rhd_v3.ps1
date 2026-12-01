# RHD 剖面的第三代筛选（2026-11-28，按导师要求「在 ResNet 上找到稳定增益」）
#
# 前两代的结论（都是负的，但都是「聚合方式」层面的负）：
#   mean（论文口径，I2/I6，w0.5）        ：读数被上千个贴边像素稀释，见 R50×ZN 的 0.12 px。
#   max 系（term=h 的 α-LogSumExp / ah） ：专打最坏一处，R50 上 90.40/0.1468/0.714、90.20/0.1478/0.701，
#                                          与基线 90.49/0.1447/0.706 同档。
#
# 这一代先做了两个离线诊断（不占卡，脚本见 scripts/diag_rhd_sides.py、scripts/diag_rhd_term_value.py）：
#   ① 逐例量「HD 那一处离另一侧多远」：R50 的最坏点平均在 11–15 px 外（与 HD 换算一致），
#      现有 I2/I6 的窗口根本看不到它；两侧接近（SPARC 50.6%/48.1%，ZN 42.4%/56.0%）。
#   ② 逐例量 tail 剖面的读数：p=4/I=16 时 fp 读数 0.444，但其中 80%（中位 84.5%）来自
#      距离 ≥12 px 的**背景残漏**，不是分割误差 → p 过大会退化成 farfp（那条已经判负）。
#      故这一代只跑 p=1 / p=2 两档，不跑 p=4。
#
# 六个臂（都保持「份额 ≈48%」，w 由离线读数反算，不是拍脑袋）：
#   1-2  mean  I16 w0.19 ：只把窗口从 6 扩到 16（读数 0.238），检验「封顶」是不是唯一原因
#   3-4  tail  p1  I16 w0.41 ：误差区上的平均距离（分母只吃 r>0，去掉 GT 内部稀释）
#   5-6  tail  p2  I8  w0.18 ：温和的尾部偏置（读数 0.255），p=2 时远场泄漏还未占主导
#
# 判定（出数前定死）：主判格 R50×Zhongnan（唯一基线 91.73/0.560 的格），次判格 R50×SPARC。
#   过线门槛 Dice ≥ +0.5 且 HD ≤ -0.1 mm；单 seed 只作筛选，过线才开 3 seed（42/317/1029）。
#   若六臂全不过线：RHD 这条线在 R50 上按「聚合方式已穷尽」写负结果，转 FGR 定位实验。
#
# 口径：--recipe a0、--arch baseline --vit_layers 0、seed 42、bs8、100 ep、lists_official。
# 排位：优先级表登记 p=52（当前卡空闲，立即接卡）。
#
# 用法：powershell -ExecutionPolicy Bypass -File scripts\queue_rhd_v3.ps1 -DryRun
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
Add-Type -Namespace Win32 -Name PowerRhdV3 -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
"@
[Win32.PowerRhdV3]::SetThreadExecutionState([uint32]"0x80000000" -bor [uint32]1) | Out-Null

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 52

$statusPath = Join-Path $logDir "queue_rhd_v3_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}

$r50 = @("--arch", "baseline", "--vit_layers", "0")
function Common() {
    @("train.py", "--dataset", "Carotid",
      "--list_dir", "./lists/lists_official",
      "--recipe", "a0",
      "--seed", "42", "--batch_size", "8", "--grad_accum", "1",
      "--max_epochs", "100", "--eval_test_every", "0",
      "--loss", "rhd", "--rhd_base", "bce_dice_sum", "--rhd_term", "sym")
}

$jobs = @(
    @{ n = "1"; name = "R50DC-SPARC-rhd-meanI16"; args = (Common) + $r50 + @("--subset", "SPARC") + @("--rhd_profile", "mean", "--rhd_iters", "16", "--rhd_w", "0.19") },
    @{ n = "2"; name = "R50DC-ZN-rhd-meanI16";    args = (Common) + $r50 + @("--subset", "Zhongnan") + @("--rhd_profile", "mean", "--rhd_iters", "16", "--rhd_w", "0.19") },
    @{ n = "3"; name = "R50DC-SPARC-rhd-tailP1I16"; args = (Common) + $r50 + @("--subset", "SPARC") + @("--rhd_profile", "tail", "--rhd_p", "1", "--rhd_iters", "16", "--rhd_w", "0.41") },
    @{ n = "4"; name = "R50DC-ZN-rhd-tailP1I16";    args = (Common) + $r50 + @("--subset", "Zhongnan") + @("--rhd_profile", "tail", "--rhd_p", "1", "--rhd_iters", "16", "--rhd_w", "0.41") },
    @{ n = "5"; name = "R50DC-SPARC-rhd-tailP2I8";  args = (Common) + $r50 + @("--subset", "SPARC") + @("--rhd_profile", "tail", "--rhd_p", "2", "--rhd_iters", "8", "--rhd_w", "0.18") },
    @{ n = "6"; name = "R50DC-ZN-rhd-tailP2I8";     args = (Common) + $r50 + @("--subset", "Zhongnan") + @("--rhd_profile", "tail", "--rhd_p", "2", "--rhd_iters", "8", "--rhd_w", "0.18") }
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
Write-Host "[rhd_v3] queue finished"

