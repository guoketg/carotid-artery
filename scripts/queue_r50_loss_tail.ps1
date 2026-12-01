# R50+DecoderCup 上的三条「非贴边」损失筛选（2026-11-27 用户指派，排到队尾）
#
# 为什么是这三条：R50+DecoderCup（--arch baseline --vit_layers 0）上，距离图/边界带一族
# 已经各跑一遍（RHD sym/ah/h、cvartail 三 seed、组合 DL、Kervadec Boundary），幅度都在
# 门槛以下；且 Kervadec Boundary 与 DDBE(lapf) 叠加两格都是负向（SPARC 90.05/0.153/0.75、
# 中南 91.65/0.132/0.57 对 DDBE 单挂 90.376/0.14727/0.7472、92.009/0.12565/0.5471）。
# 要与 DDBE 可加，损失必须落在另一个统计量上，故本批只跑：
#   1-2  mom   ：全局形状矩匹配（面积 + 质心 + 二阶中心矩），完全不看单个像素
#   3-4  bdice ：轮廓带 Dice（boundary-IoU 软版），只罚轮廓带内、不碰远处
#   5-6  farfp ：远处假阳性项（老开关，但该宿主上从未跑过），专打 HD 尾部的孤立小块
#
# 判定（出数前定死）
#   主判格 = R50×Zhongnan，因为只有那一格 DDBE(lapf) 本身在增益（92.009/0.12565/0.5471），
#   只有在这一格上「损失 + DDBE」才有可加性可谈。次判格 = R50×SPARC（DDBE 本身双负）。
#   单臂绝对读数三项全记；过线门槛 ΔDice ≥ +0.5 且 ΔHD ≤ -0.1 mm；单 seed 只作筛选。
#   第一轮只跑「损失单挂」；胜者第二轮才叠 DDBE(lapf)（另挂，不进本队）。
#
# 口径：--recipe a0（AdamW 1e-4 / wd 0.01 / cosine→1e-6 / clip 1.0 / bs8 ga1 / 100 ep /
#   lists_official / best-val）；基座固定 --arch baseline --vit_layers 0。
#   注意 mom / bdice 的「基础项」在 trainer.py 里固定为 A0 的 BCE+Dice 各 1.0，
#   与 --recipe a0 的基线同口径，因此与 A0 基线是单变量。
#
# 排位：优先级表登记 p=4（低于 stack 的 5），即排在所有在跑/已挂的队列之后跑。
#
# 用法：
#   powershell -ExecutionPolicy Bypass -File scripts\queue_r50_loss_tail.ps1 -DryRun
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
Add-Type -Namespace Win32 -Name PowerR50Loss -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
"@
$ES_CONTINUOUS = [uint32]"0x80000000"
$ES_SYSTEM_REQUIRED = [uint32]1
[Win32.PowerR50Loss]::SetThreadExecutionState([uint32]($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)) | Out-Null

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 4

$statusPath = Join-Path $logDir "queue_r50_loss_tail_status.csv"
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
    @{ n = "1"; name = "R50DC-SPARC-mom";   args = (Common) + $r50 + @("--subset", "SPARC") + @("--loss", "mom", "--mom_w", "1.0") },
    @{ n = "2"; name = "R50DC-ZN-mom";      args = (Common) + $r50 + @("--subset", "Zhongnan") + @("--loss", "mom", "--mom_w", "1.0") },
    @{ n = "3"; name = "R50DC-SPARC-bdice"; args = (Common) + $r50 + @("--subset", "SPARC") + @("--loss", "bdice", "--bdice_w", "0.5", "--bdice_tau", "2") },
    @{ n = "4"; name = "R50DC-ZN-bdice";    args = (Common) + $r50 + @("--subset", "Zhongnan") + @("--loss", "bdice", "--bdice_w", "0.5", "--bdice_tau", "2") },
    @{ n = "5"; name = "R50DC-SPARC-farfp"; args = (Common) + $r50 + @("--subset", "SPARC") + @("--loss", "farfp", "--far_w", "0.1", "--far_margin", "10") },
    @{ n = "6"; name = "R50DC-ZN-farfp";    args = (Common) + $r50 + @("--subset", "Zhongnan") + @("--loss", "farfp", "--far_w", "0.1", "--far_margin", "10") }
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
Write-Host "[r50_loss_tail] queue finished"
