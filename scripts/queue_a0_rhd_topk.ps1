# RHD topk 剖面六臂（2026-11-30，用户提出「两侧各取 top-k、不要平均」）
#
# 立项依据（两条实测，不是推测）：
#   ① 旧 RHD 三档 term 全是均值型。term=h 的 alpha 默认 150，而剖面值域只有 [0,I]（I≤6），
#      exp(v/150)≈1+v/150 使 LogSumExp 数值上退化为算术均值（实测相对偏差 I2 1.2e-3 / I6 3.4e-3）；
#      term=ah 是「两个均值取最大」，仍是均值。所以「max 口径已判负」这条旧结论不成立，
#      R50 上从未真正测过尾部聚合。
#   ② 真实基线 checkpoint 上的梯度探针（scripts/probe_rhd_topk_share.py，8 批 × bs4）：
#      mean_I2 与主损失梯度的 cos = +0.673(ZN) / +0.651(SPARC) —— 高度重合，本质是加权 CE；
#      topk_k64 的 cos = +0.087(ZN) / +0.090(SPARC) —— 近乎正交，提供主损失没有的方向。
#      另：mean 剖面的分子里远端错检只占 1.88%，其余全是背景常数（smoke C4）。
#
# 与 CVaR 的三处差别（rhdcvar 四臂全负的成因就在这里）：
#   排序键是纯距离 D 而非 e=|p−gt|·D；错检/漏检分开各取 k 个；距离不封顶。
#
# 权重标定（同探针，目标梯度份额 ≈20%，与旧 RHD 臂 w=0.5×rho0.50=0.25→20.2% 对齐）：
#   k=16  rho≈43.3 → w=0.005    k=64  rho≈18.4 → w=0.012    k=256 rho≈7.0 → w=0.032
#   w 数值小是因为梯度集中在 k 个像素上（分母就是 k），不是项弱。
#
# 参照（a0，seed 42，100 ep，best-val）：
#   R50×ZN    基线 91.734/0.13038/0.5600 ；RHD mean I2 91.908/0.12678/0.5438
#   R50×SPARC 基线 90.517/0.14392/0.6871 ；RHD mean I2 90.399/0.14658/0.7361
#
# 判定（跑前定死）：
#   ① 主判：对同格 baseline，ΔDice ≥ +0.5 且 ΔHD ≤ −0.1 mm → 开 3 seed(42/317/1029)。
#   ② 机制判据（比主判更重要）：k 的单调性。
#      k 越小越集中尾部。若 k16 > k64 > k256 且都优于 mean，说明「去掉 1/N 稀释」是真机制；
#      若三档乱序或都贴着 baseline，说明尾部聚合在本数据上仍不成立，损失轴到此为止。
#   ③ 护栏：HD 变差即判负，不看 Dice 单指标（HD 是本项的立项目标）。
#
# 用法：powershell -ExecutionPolicy Bypass -File scripts\queue_a0_rhd_topk.ps1 -DryRun
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
Add-Type -Namespace Win32 -Name PowerRhdTopk -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
"@
[Win32.PowerRhdTopk]::SetThreadExecutionState([uint32]"0x80000000" -bor [uint32]1) | Out-Null

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 14

$statusPath = Join-Path $logDir "queue_a0_rhd_topk_status.csv"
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
      "--rhd_profile", "topk", "--rhd_topk_scale", "16")
}

# k=64 主臂先跑（两库），再做 k16 / k256 的集中度消融
$jobs = @(
    @{ n = "1"; name = "R50DC-ZN-topk-k64";     args = (Common "Zhongnan") + @("--rhd_topk", "64",  "--rhd_w", "0.012") },
    @{ n = "2"; name = "R50DC-SPARC-topk-k64";  args = (Common "SPARC")    + @("--rhd_topk", "64",  "--rhd_w", "0.012") },
    @{ n = "3"; name = "R50DC-ZN-topk-k16";     args = (Common "Zhongnan") + @("--rhd_topk", "16",  "--rhd_w", "0.005") },
    @{ n = "4"; name = "R50DC-SPARC-topk-k16";  args = (Common "SPARC")    + @("--rhd_topk", "16",  "--rhd_w", "0.005") },
    @{ n = "5"; name = "R50DC-ZN-topk-k256";    args = (Common "Zhongnan") + @("--rhd_topk", "256", "--rhd_w", "0.032") },
    @{ n = "6"; name = "R50DC-SPARC-topk-k256"; args = (Common "SPARC")    + @("--rhd_topk", "256", "--rhd_w", "0.032") }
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
Write-Host "[rhd-topk] queue finished"