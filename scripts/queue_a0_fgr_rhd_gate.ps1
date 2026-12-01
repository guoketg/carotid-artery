# A0 + lists_official：门控加权区域 HD 损失（--loss rhd --rhd_gate 1）两臂（2026-11-25）。
#
# 动机（由 11-25 负结果反推）：RHD 在 DDBE/FGR 上都判负——同域 4/4 负收益，跨中心还把这 +1.94
# 的正向迁移抹成 −1.90，ASSD 从 0.2200 崩到 0.5728。最一致的解释是它把边界项摊到全图，
# 在超声斑块那种「边界本身就模糊、标注者间差异大」的位置硬锐化 = 拟合标注噪声。
# FGR 的门控高频响应 last_gated_hf（B,1,H,W，高频证据 × 门信任度）正好能指出
# 「哪些位置值得追问边界误差」；把它做成 RHD 的空间权重 w = 1 + γ·m，
# 让距离项只在证据强的位置生效，其余位置近乎放松。
#
# 两臂（与历史 FGR+RHD I6 逐字相同，只多 --rhd_gate 1 --rhd_gate_gamma 1.0）：
#   1. A0-PUNET-SPARC-fgr-rhdI6-gated
#   2. A0-PUNET-ZN-fgr-rhdI6-gated
# 同格的无门对照已存在（queue_a0_fgr_rhd.ps1 的那两臂），收口后直接配对检验。
#
# 口径：--recipe a0 / lists_official / seed 42 / bs8+ga1 / 100 ep / select_val 1。
# 每臂约 30 min（FGR 实测 epoch 16 s），两臂约 1 h。
#
# 用法：
#   powershell -ExecutionPolicy Bypass -File scripts\queue_a0_fgr_rhd_gate.ps1 -DryRun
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
$statusPath = Join-Path $logDir "queue_a0_fgr_rhd_gate_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}

$unet = @("--arch", "unet", "--unet_style", "plain", "--unet_base", "64")
$fgr  = @("--fgr", "1")
$rhd  = @("--loss", "rhd", "--rhd_base", "bce_dice_sum",
          "--rhd_term", "sym", "--rhd_w", "0.5", "--rhd_iters", "6")
$gate = @("--rhd_gate", "1", "--rhd_gate_gamma", "1.0")
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

function Common {
    @("train.py", "--dataset", "Carotid",
      "--list_dir", "./lists/lists_official",
      "--recipe", "a0",
      "--seed", "42", "--batch_size", "8", "--grad_accum", "1",
      "--max_epochs", "100", "--eval_test_every", "0")
}

$jobs = @(
    @{ n = "1"; name = "A0-PUNET-SPARC-fgr-rhdI6-gated"; args = (Common) + $unet + @("--subset", "SPARC") + $fgr + $rhd + $gate },
    @{ n = "2"; name = "A0-PUNET-ZN-fgr-rhdI6-gated";    args = (Common) + $unet + @("--subset", "Zhongnan") + $fgr + $rhd + $gate }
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
}
Write-Host "[a0_fgr_rhd_gate] queue finished"
