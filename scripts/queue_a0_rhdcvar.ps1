# rhdcvar：RHD × CVaR 按「距离轴」分工的四臂（2026-11-29，用户提出「结合两者特征改损失」）
#
# 设计（`--loss rhdcvar`）：
#   L = A0 基础项(BCE+Dice 各 1.0) + w_in·RHD(tail, p=1, I=16) + w_far·CVaR(q=0.02, 距离偏移 I)
#   0~I 像素 → RHD 的 d+ 剖面（窗口外恒为 I、梯度为 0）；>I → CVaR 用 (D−I)_+ 只看超出窗口的错误。
#   两项像素集合不相交，避免同一批像素被两次计权（RHD 叠结构项互覆、cvar 与 RHD cos=0.64 共线
#   都是重复计权的已知证据）。
#
# 权重（不用猜，按 §10.3 的份额法反解）：
#   scripts\probe_rhdcvar_share.py 在 A0 的 R50×Zhongnan 基线 checkpoint 上（5 批 × bs4）测到
#     rho_in = ‖g_in‖/‖g_main‖ = 0.368，cos=0.033
#     rho_far = ‖g_far‖/‖g_main‖ = 3.498，cos=0.161   （top-k 只推千像素级，梯度很尖）
#   按「各占约 24 个百分点的份额」反解：w_in = 0.65，w_far = 0.07（默认即此值）。
#   注意 rho 是训练末期估计，早期 |p−gt| 更大、rho 更高，故份额只会更大不会更小。
#
# 四臂 = {U-Net plain, R50+DecoderCup} × {SPARC, Zhongnan}，与 cvar 四臂、RHD v3 六臂同格可比。
# 参照（a0，seed 42）：R50×SPARC 90.517/0.14392/0.6871；R50×ZN 91.734/0.13038/0.5600
#                    U-Net×SPARC 88.831/0.17515/0.8494；U-Net×ZN 90.472/0.15387/0.7223
#
# 判定（提前定死）：单 seed 筛选，ΔDice≥+0.5 且 ΔHD≤−0.1 mm 才开 3 seed；
#   另加一条只看分工是否成立的判据：窗口外项在训练中是否衰减（rhs_far 分项打点）。
#
# 用法：powershell -ExecutionPolicy Bypass -File scripts\queue_a0_rhdcvar.ps1 -DryRun
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
Add-Type -Namespace Win32 -Name PowerRhdCvar -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
"@
[Win32.PowerRhdCvar]::SetThreadExecutionState([uint32]"0x80000000" -bor [uint32]1) | Out-Null

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 13

$statusPath = Join-Path $logDir "queue_a0_rhdcvar_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}

$r50 = @("--arch", "baseline", "--vit_layers", "0")
$unet = @("--arch", "unet", "--unet_style", "plain", "--unet_base", "64")
function Common() {
    @("train.py", "--dataset", "Carotid",
      "--list_dir", "./lists/lists_official",
      "--recipe", "a0",
      "--seed", "42", "--batch_size", "8", "--grad_accum", "1",
      "--max_epochs", "100", "--eval_test_every", "0",
      "--loss", "rhdcvar")
}

$jobs = @(
    @{ n = "1"; name = "R50DC-ZN-rhdcvar";    args = (Common) + $r50 + @("--subset", "Zhongnan") },
    @{ n = "2"; name = "R50DC-SPARC-rhdcvar"; args = (Common) + $r50 + @("--subset", "SPARC") },
    @{ n = "3"; name = "UNET-SPARC-rhdcvar";  args = (Common) + $unet + @("--subset", "SPARC") },
    @{ n = "4"; name = "UNET-ZN-rhdcvar";     args = (Common) + $unet + @("--subset", "Zhongnan") }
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
Write-Host "[rhdcvar] queue finished"

