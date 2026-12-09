# Add the missing 3-seed runs for the ResNet-50 baseline and DeepLabv3+.
# seed 42 already exists; this queue runs 317/1029 on SPARC and Zhongnan.
# It waits for the four-freq queue and its watchdog to finish, then runs single-process.
param([switch]$DryRun)

$ErrorActionPreference = "Continue"
$Root = "E:\mkl\code\python_code\carotid-artery"
$Python = Join-Path $Root "venv\Scripts\python.exe"
$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$statusPath = Join-Path $logDir "queue_add3seed_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}

# Prevent Windows sleep while the queue is active.
if (-not ("NativeSleep" -as [type])) {
    Add-Type @"
using System;
using System.Runtime.InteropServices;
public class NativeSleep {
    [DllImport("kernel32.dll", CharSet = CharSet.Auto, SetLastError = true)]
    public static extern uint SetThreadExecutionState(uint esFlags);
}
"@
}
[void][NativeSleep]::SetThreadExecutionState([uint32]2147483649)

$done = @{}
try {
    Import-Csv -Path $statusPath | ForEach-Object {
        if ($_.job -and $_.exit_code -eq "0") { $done[$_.job] = $true }
    }
} catch {}

. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 8

if (-not $DryRun) {
    # 四方法队列（p=9）及其看门狗必须先收口。方向在这里校验：
    # 若有人把 add3 的 p 调到 ≥9，启动即抛错，而不是静默空转（2026-12-08 互锁）。
    Wait-ForScriptAhead -Pattern '(queue_four_freq_a0_3seed|watch_four_freq)\.ps1' `
                        -PrioritySource 'queue_four_freq_a0_3seed.ps1' -Label 'four-freq'
    while (Get-CimInstance Win32_Process -Filter "name='python.exe'" |
        Where-Object { $_.CommandLine -match 'train\.py' }) {
        Write-Host "[add3] waiting for the last training process to exit..."
        Start-Sleep -Seconds 30
    }
    Start-Sleep -Seconds 60
}

$methods = @(
    @{ key = "resnet";  name = "ResNet50-DecoderCup"; args = @("--arch", "baseline", "--vit_layers", "0") },
    @{ key = "deeplab"; name = "DeepLabv3Plus";       args = @("--arch", "deeplabv3p", "--deeplab_os", "8") }
)
$subsets = @("SPARC", "Zhongnan")
$seeds = @(317, 1029)
$common = @(
    "train.py",
    "--dataset", "Carotid", "--list_dir", "./lists/lists_official",
    "--recipe", "a0", "--img_size", "224", "--num_workers", "1",
    "--eval_test_every", "0", "--max_epochs", "100",
    "--batch_size", "8", "--grad_accum", "1"
)
# 2026-12-09 事故：$common 漏写 train.py，python 把 --dataset 当自身选项秒退，队列在最前面挂掉。
# 启动即校验，宁可当场报错，也不要等到 GPU 空转半天。
if ($common[0] -ne "train.py") { throw "作业参数必须以 train.py 开头（当前为 '$($common[0])'）" }
if (-not (Test-Path -LiteralPath $Python)) { throw "python 不存在：$Python" }

foreach ($m in $methods) {
    foreach ($subset in $subsets) {
        foreach ($seed in $seeds) {
            $jobName = "ADD3-$($m.key.ToUpper())-$subset-s$seed"
            if ($done.ContainsKey($jobName)) {
                Write-Host "[$jobName] already done, skip"
                continue
            }
            $tag = "add3_$($m.key)_s$seed"
            $args = $common + $m.args + @("--subset", $subset, "--seed", "$seed", "--tag", $tag)
            Write-Host "[$jobName] $Python $($args -join ' ')"
            if ($DryRun) { continue }

            $start = Get-Date
            $log = Join-Path $logDir ("add3_" + $m.key + "_" + $subset.ToLower() + "_s" + $seed + "_" + $start.ToString("yyyyMMdd_HHmmss") + ".log")
            & $Python @args *> $log
            $code = $LASTEXITCODE
            $end = Get-Date
            $minutes = [math]::Round(($end - $start).TotalMinutes, 1)
            "{0},{1},{2},{3},{4},{5}" -f $jobName, $start, $end, $minutes, $code, $log |
                Out-File -FilePath $statusPath -Append -Encoding utf8
            if ($code -ne 0) {
                Write-Host "[fail] $jobName exit=$code; continue"
            }
        }
    }
}
Write-Host "[add3] queue finished"
