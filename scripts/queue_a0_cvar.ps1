# CVaR 尾部损失（--loss cvartail）的 A0 口径四臂（2026-11-29，用户指派「a0 下没有就补上」）
#
# 事实核对（开跑前）：
#   已有 cvartail 读数全部是旧口径（200 ep / bs4+ga2 / SGD 0.01 / 0.5CE+0.5Dice / lists_Carotid2D）：
#     U-Net×SPARC  W0.1Q0.1 → 87.37 / 0.200 / 0.96（基线 86.55 / 0.225 / 1.14）
#     R50×SPARC    剂量五档 W0.05~1.0、Q0.02 → 最好 90.60 / 0.1457 / 0.6947（基线 90.4903 / 0.14473 / 0.7062）
#     R50×SPARC    3 seed W0.1 → 三 seed 无一过线
#   A0 口径（AdamW 1e-4 / 100 ep / bs8 ga1 / BCE+Dice 各 1.0 / lists_official / best-val）**零 run**。
#
# 本次四臂 = {U-Net plain, R50+DecoderCup} × {SPARC, Zhongnan}，与 §14-A 的 RHD 四格同表可比。
#   基础项改用 `--tl_base bce_dice_sum`（A0 的 BCE+Dice 各 1.0），否则「A0 基线 → +cvartail」
#   会同时动基础项与附加项，不是单变量（与 `--rhd_base` 同一套处理，冒烟 scripts\smoke_cvar_a0.py 全绿）。
#   附加项沿用原始配方 W0.1 / Q0.1 / A0.05，不做剂量扫描（旧口径五档已证明剂量不是闸门）。
#
# 参照（a0，metrics.csv 逐例平均）：
#   U-Net×SPARC 88.831 / 0.17515 / 0.8494；U-Net×ZN 90.472 / 0.15387 / 0.7223
#   R50×SPARC  90.517 / 0.14392 / 0.6871；R50×ZN 91.734 / 0.13038 / 0.5600
#
# 判定（出数前定死，沿用全场规则）：单 seed 只作筛选，ΔDice ≥ +0.5 且 ΔHD ≤ −0.1 mm 才开 3 seed。
# 顺序：先 Zhongnan 的 R50 格（模块侧正读数集中在这一格，且有 91.734 的最高基线），再 SPARC，
#       最后 U-Net 两格（cvartail 历史上唯一兑现过的宿主，检验 a0 配方下是否还在）。
#
# 排位：优先级表登记 p=11（当前卡空闲，立即接卡）。
# 用法：powershell -ExecutionPolicy Bypass -File scripts\queue_a0_cvar.ps1 -DryRun
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
Add-Type -Namespace Win32 -Name PowerCvarA0 -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
"@
[Win32.PowerCvarA0]::SetThreadExecutionState([uint32]"0x80000000" -bor [uint32]1) | Out-Null

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 11

$statusPath = Join-Path $logDir "queue_a0_cvar_status.csv"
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
      "--loss", "cvartail", "--tl_base", "bce_dice_sum",
      "--tl_w", "0.1", "--tl_q", "0.1", "--tl_area_w", "0.05")
}

$jobs = @(
    @{ n = "1"; name = "R50DC-ZN-cvarA0";    args = (Common) + $r50 + @("--subset", "Zhongnan") },
    @{ n = "2"; name = "R50DC-SPARC-cvarA0"; args = (Common) + $r50 + @("--subset", "SPARC") },
    @{ n = "3"; name = "UNET-SPARC-cvarA0";  args = (Common) + $unet + @("--subset", "SPARC") },
    @{ n = "4"; name = "UNET-ZN-cvarA0";     args = (Common) + $unet + @("--subset", "Zhongnan") }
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
Write-Host "[cvar_a0] queue finished"
