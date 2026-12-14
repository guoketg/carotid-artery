# 归因叠加臂（2026-12-07 用户指派）：旧训练配置 + 统一划分 + a0 预处理，三项叠加。
# 导师要求数据划分统一，故固定 lists_official（280/160），不换划分。
# 与今日 ATTR3_R_S（res + SGD + a0 + bs8/ga1 + bce_dice_sum + 200 ep + best-val = 87.59）
# 相比，本臂只同时打开三个旧开关：
#   ① 损失 0.5CE+0.5Dice（--loss ce_dice）
#   ② batch 4 + grad_accum 2
#   ③ 取最后一轮（--select_val 0）
# 预处理保持 a0（排除 legacy），划分保持官方；因此结果与 87.59 同测试集、可直接相减。
# 判定：若落到 ~86.5，说明这三个开关叠加就能解释 2 点差；若仍在 ~87.3，剩余只能归给
#       legacy 预处理或代码漂移。排位 p=3，高于不确定性门四臂（p=0）。
#
# 用法：powershell -ExecutionPolicy Bypass -File scripts\queue_attr_stack.ps1 -DryRun
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun
)

$ErrorActionPreference = "Continue"
Add-Type -Namespace Win32 -Name PowerAttrStack -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
"@
[Win32.PowerAttrStack]::SetThreadExecutionState([uint32]"0x80000000" -bor [uint32]1) | Out-Null

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 3

$statusPath = Join-Path $logDir "queue_attr_stack_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}

$job = @{
    name = "ATTRSTACK-3SWITCH-SPARC"
    args = @(
        "train.py", "--dataset", "Carotid",
        "--list_dir", "./lists/lists_official", "--subset", "SPARC",
        "--seed", "42", "--img_size", "224", "--num_workers", "1",
        "--eval_test_every", "0",
        "--arch", "unet", "--unet_style", "res", "--unet_base", "64",
        "--recipe", "a0",
        "--optim", "sgd", "--base_lr", "0.01", "--wd", "0", "--sched", "poly",
        "--clip_grad", "0", "--max_epochs", "200",
        "--batch_size", "4", "--grad_accum", "2",
        "--loss", "ce_dice", "--select_val", "0", "--a0_prep", "1",
        "--tag", "ATTRSTACK_3SW"
    )
}

while (-not $DryRun -and ((Get-TrainingProcess) -or (Get-OtherQueue))) {
    Write-Host "[$($job.name)] busy, waiting 60s... blocked by: $(Get-BlockReason)"
    Start-Sleep -Seconds 60
}
Write-Host "[$($job.name)] $Python $($job.args -join ' ')"
if ($DryRun) { Write-Host "[attr_stack] dry run finished"; exit 0 }

$lock = Enter-LaunchLock
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
$jobLog = Join-Path $logDir "attrstack_3sw_$ts.log"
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
Write-Host "[$($job.name)] end exit=$code ${minutes}min log=$jobLog"
Write-Host "[attr_stack] queue finished"
