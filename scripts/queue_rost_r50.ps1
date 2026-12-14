# ROST（Rewriter-Only Staged Training）：冻结档对照（2026-11-29，用户指派「先都试一下」）
#
# 问题：FGR-Cross 在 R50 上单挂只涨 +0.44（91.734 → 92.17），而 32 个损失臂全负。
# 假设：不是改写器太小，是它的梯度被已饱和的语义通路稀释（实测 rewrite 项对主损失的
#       梯度份额约 24 个百分点）。若成立，把阶段一权重冻住、只让改写器承担梯度就该涨。
#
# 协议（两阶段，口径全部沿用 a0）：
#   Stage 1 = 现成的 A0 基线 checkpoint（不重跑，用 --no_pretrain 之外的 load_from 之后再覆写）
#   Stage 2 = 40 ep，`--freeze <档>`，`--freeze_lr 1e-3`，其余仍是 recipe a0 的 BCE+Dice 各 1.0
#
# 三档（关键差异是「谁能跟着动」，改写器在所有档里都训练）：
#   fgr      = 只训四级 FGR-Cross               R50 上 691,568 / 20.2M = 3.4%
#   fgr_head = 改写器 + 分割头（130 参数）
#   fgr_dec  = 改写器 + 整个 DecoderCup + 头    R50 上 8,082,000 量级 = 40%
#   （plain U-Net 宿主上是 2,788,160 / 31.7M = 8.8%、40.6%，与 R50 不是等剂量，不能横比 Δ）
#
# 参照（a0，seed 42，全部 100 ep 联合训练）：
#   R50×ZN    基线 91.734/0.13038/0.5600 ；FGR-Cross 单挂 92.17/0.122/0.500
#   R50×SPARC 基线 90.517/0.14392/0.6871 ；FGR-Cross 单挂 90.69/0.143/0.690
#
# 判定（跑前定死）：
#   ① 主判：对「同格 FGR-Cross 单挂」ΔDice ≥ +0.5 且 ΔHD ≤ −0.1 mm —— 过线说明
#      「梯度分配」是真瓶颈，阶段二就写进论文当第二个贡献（训练策略轴）。
#   ② 副判（更重要）：三档的排序。
#      fgr < fgr_head < fgr_dec  → 增益来自解码器协同，改写器单独不够（说明证据要配合修正器）；
#      fgr ≈ fgr_dec             → 解码器不必动，纯梯度解耦就够（主张更强、更便宜）；
#      fgr 最好                   → 冻结越彻底越好，梯度稀释是主因。
#   ③ 若三档全落在 91.7~92.0，说明改写器单独无法复现联合训练的 92.17：
#      增益来自骨干与改写器的共适应，那么第二个创新点必须回到结构，不在这条线上继续投入。
#
# 用法：powershell -ExecutionPolicy Bypass -File scripts\queue_rost_r50.ps1 -DryRun
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
Add-Type -Namespace Win32 -Name PowerRost -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
"@
[Win32.PowerRost]::SetThreadExecutionState([uint32]"0x80000000" -bor [uint32]1) | Out-Null

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 12

$statusPath = Join-Path $logDir "queue_rost_r50_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}

$modelDir = "E:\mkl\code\python_code\model\TU_Carotid224"
$base = @{
    "Zhongnan" = Join-Path $modelDir "TU_pretrain_R50-ViT-B_16_skip3_vitL0_epo100_bs8_lr0.0001_224_s42_Zhongnan_lbcedicesum_a0rec_adamw_clip1\best_model.pth"
    "SPARC"    = Join-Path $modelDir "TU_pretrain_R50-ViT-B_16_skip3_vitL0_epo100_bs8_lr0.0001_224_s42_SPARC_lbcedicesum_a0rec_adamw_clip1\best_model.pth"
}
foreach ($k in $base.Keys) {
    if (-not (Test-Path $base[$k])) { throw "阶段一权重不存在：$k -> $($base[$k])" }
}

$r50 = @("--arch", "baseline", "--vit_layers", "0")
function Common([string]$subset) {
    @("train.py", "--dataset", "Carotid",
      "--list_dir", "./lists/lists_official",
      "--recipe", "a0",
      "--seed", "42", "--batch_size", "8", "--grad_accum", "1",
      "--max_epochs", "40", "--eval_test_every", "0",
      "--fgr", "1", "--fgr_pos", "dec", "--fgr_cross", "1",
      "--init_ckpt", $base[$subset],
      "--freeze_lr", "1e-3")
}

$jobs = @(
    @{ n = "1"; name = "R50DC-ZN-rost-fgr";      args = (Common "Zhongnan") + $r50 + @("--subset", "Zhongnan", "--freeze", "fgr") },
    @{ n = "2"; name = "R50DC-ZN-rost-fgrhead";  args = (Common "Zhongnan") + $r50 + @("--subset", "Zhongnan", "--freeze", "fgr_head") },
    @{ n = "3"; name = "R50DC-ZN-rost-fgrdec";   args = (Common "Zhongnan") + $r50 + @("--subset", "Zhongnan", "--freeze", "fgr_dec") },
    @{ n = "4"; name = "R50DC-SPARC-rost-fgr";     args = (Common "SPARC") + $r50 + @("--subset", "SPARC", "--freeze", "fgr") },
    @{ n = "5"; name = "R50DC-SPARC-rost-fgrhead"; args = (Common "SPARC") + $r50 + @("--subset", "SPARC", "--freeze", "fgr_head") },
    @{ n = "6"; name = "R50DC-SPARC-rost-fgrdec";  args = (Common "SPARC") + $r50 + @("--subset", "SPARC", "--freeze", "fgr_dec") }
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
Write-Host "[rost] queue finished"
