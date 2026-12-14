# 表 1 补实验队列（接在 queue_repro_paper_3090.ps1 之后自动运行，2026-12-10 夜）。
#
# 目的（用户确认：关键实验全部发车，且夜间 GPU 不空转）：
#   阶段 A（公平性对照，最重要）：
#     对比方法（R50+DecoderCup / BDFR-Net / DeepLabv3+）也做同样的二阶段微调
#     （15 epoch、lr 1e-5、bs4+ga2，从各自 s42 的 100 epoch best_model 初始化）。
#     用于分离「FCCF 的贡献」与「二阶段微调配方的贡献」。
#   阶段 B（频域 baseline）：R50 + FreqFusion（--ffusion 1，NeurIPS 2024 频率融合），
#     补齐表 1「经典网络与频域方法对比」中 R50 骨干上只有一个频域方法的缺口。
#   阶段 C（统计加强）：主方法 R50-fccf 与 Ours(SFT) 各补 2 个 seed（2027/3407），
#     把主结果从 3 seed 扩到 5 seed；若论文仍按 3 seed 报告，这两个 seed 留作稳健性备用。
#
# 排程约定：
#   1. 启动后先等 queue_repro_paper_3090.ps1 进程消失（每 60 s 探一次），再开工；
#   2. 每个 job 前等所有 train.py 退出（单卡串行，避免并发抢显存）；
#   3. 全程 SetThreadExecutionState 防系统休眠，避免夜间空转；
#   4. 每完成一个 job 追加一行到 logs\queue\queue_sft_controls_3090_status.csv，
#      重跑时按 exit_code=0 自动跳过。
#
# 用法：
#   powershell -ExecutionPolicy Bypass -File scripts\queue_sft_controls_3090.ps1 -DryRun
#   powershell -ExecutionPolicy Bypass -File scripts\queue_sft_controls_3090.ps1
param(
    [string]$Python = "",
    [string]$Root = "",
    [string]$DataRoot = "H:\zc\SPARC\SPARC",
    [int]$NumWorkers = 1,
    [switch]$DryRun,
    [switch]$NoWaitPrev
)
$ErrorActionPreference = "Continue"
if (-not $Root) { $Root = Split-Path -Parent $PSScriptRoot }
if (-not $Python) { $Python = Join-Path $Root "venv\Scripts\python.exe" }
$ModelRoot = Join-Path (Split-Path -Parent $Root) "model\TU_Carotid224"
$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$statusPath = Join-Path $logDir "queue_sft_controls_3090_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

# ---- 防休眠：整夜保持系统唤醒 ----
try {
    $sig = '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
    $sleepUtil = Add-Type -MemberDefinition $sig -Name "SleepUtilSftCtl" -Namespace Win32 -PassThru
    $ES_CONTINUOUS = [uint32]"0x80000000"
    $ES_SYSTEM_REQUIRED = [uint32]1
    $sleepUtil::SetThreadExecutionState([uint32]($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)) | Out-Null
} catch {}

$done = @{}
try {
    Import-Csv -Path $statusPath | ForEach-Object {
        if ($_.job -and $_.exit_code -eq "0") { $done[$_.job] = $true }
    }
} catch {}

$common = @(
    "train.py", "--dataset", "Carotid",
    "--list_dir", "./lists/lists_official",
    "--root_path", $DataRoot,
    "--recipe", "a0", "--img_size", "224", "--num_workers", "$NumWorkers",
    "--eval_test_every", "0"
)
$seeds = @(42, 317, 1029)
$extraSeeds = @(2027, 3407)
$subsets = @("SPARC", "Zhongnan")
$r50 = @("--arch", "baseline", "--vit_layers", "0")
$fccf = @("--fgr", "1", "--fgr_pos", "dec", "--fgr_mode", "whole", "--fgr_cross", "1", "--fgr_band", "split")
$ep100 = @("--max_epochs", "100")

function Get-TrainProcs {
    Get-CimInstance Win32_Process -Filter "name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match 'train\.py' }
}

function Wait-TrainQuiet {
    if ($DryRun) { return }
    while ($true) {
        if (-not (Get-TrainProcs)) { return }
        Write-Host ("[queue2] {0} train.py busy, waiting 60s..." -f (Get-Date -Format "HH:mm:ss"))
        Start-Sleep -Seconds 60
    }
}

function Wait-PrevQueue {
    if ($DryRun -or $NoWaitPrev) { return }
    while ($true) {
        $prev = Get-CimInstance Win32_Process -Filter "name='powershell.exe'" -ErrorAction SilentlyContinue |
                Where-Object { $_.CommandLine -like "*queue_repro_paper_3090.ps1*" -and $_.ProcessId -ne $PID }
        $train = Get-TrainProcs
        if (-not $prev -and -not $train) { return }
        Write-Host ("[queue2] {0} waiting: prev_queue={1} train={2}" -f `
            (Get-Date -Format "HH:mm:ss"), @($prev).Count, @($train).Count)
        Start-Sleep -Seconds 60
    }
}

function Run-Job([string]$name, [string[]]$argList) {
    if ($done.ContainsKey($name)) { Write-Host "[$name] already done, skip"; return 0 }
    Wait-TrainQuiet
    Write-Host "[$name] $Python $($argList -join ' ')"
    if ($DryRun) { return 0 }
    $ts = Get-Date -Format "yyyyMMdd_HHmmss"
    $safe = ($name -replace '[^A-Za-z0-9]+', '_').ToLower()
    $log = Join-Path $logDir ($safe + "_" + $ts + ".log")
    $start = Get-Date
    Push-Location $Root
    & $Python @argList *> $log
    $code = $LASTEXITCODE
    Pop-Location
    $end = Get-Date
    $min = [math]::Round(($end - $start).TotalMinutes, 1)
    "$name,$start,$end,$min,$code,$log" | Out-File -FilePath $statusPath -Append -Encoding utf8
    Write-Host "[$name] end exit=$code ${min}min log=$log"
    return $code
}

function Find-Ckpt42([string]$subset, [string]$tag) {
    if (-not (Test-Path $ModelRoot)) { return $null }
    $pat = "_s42_" + $subset + "_"
    $cands = Get-ChildItem $ModelRoot -Directory -ErrorAction SilentlyContinue |
             Where-Object { $_.Name.Contains($pat) -and $_.Name.Contains($tag) }
    if (-not $cands) { return $null }
    $d = $cands | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    $ck = Join-Path $d.FullName "best_model.pth"
    if (Test-Path $ck) { return $ck }
    return $null
}

Wait-PrevQueue

$fail = 0
$launched = 0

# ---------------- 阶段 A：对比方法 + 同样的二阶段微调（15 ep / lr 1e-5） ----------------
$controls = @(
    @{ Name = "SFT-base-R50";    Tag = "sft_base_r50";    Find = "repro_base";
       Arch = $r50 },
    @{ Name = "SFT-bdfr-R50";    Tag = "sft_bdfr_r50";    Find = "repro_bdfr";
       Arch = ($r50 + @("--bdfr_v2", "1")) },
    @{ Name = "SFT-deeplab-R50"; Tag = "sft_deeplab_r50"; Find = "repro_deeplab";
       Arch = @("--arch", "deeplabv3p", "--deeplab_os", "8") }
)
foreach ($ctl in $controls) {
    foreach ($subset in $subsets) {
        $ck = Find-Ckpt42 $subset $ctl.Find
        if (-not $ck) {
            if (-not $DryRun) { Write-Host "[$($ctl.Name)-$subset] no s42 ckpt ($($ctl.Find)), skip"; $fail++ }
            $ck = "<s42_best_model.pth>"
        }
        foreach ($seed in $seeds) {
            $name = $ctl.Name + "-" + $subset + "-s" + $seed
            $a = $common + @("--max_epochs", "15", "--batch_size", "4", "--grad_accum", "2", "--base_lr", "1e-5")
            $a += $ctl.Arch
            $a += @("--init_ckpt", $ck, "--tag", $ctl.Tag, "--subset", $subset, "--seed", "$seed")
            $code = Run-Job $name $a
            $launched++
            if ($code -ne 0) { $fail++ }
        }
    }
}

# ---------------- 阶段 B：R50 + FreqFusion（频域 baseline，100 ep） ----------------
foreach ($subset in $subsets) {
    foreach ($seed in $seeds) {
        $name = "R50-ffusion-" + $subset + "-s" + $seed
        $a = $common + $ep100 + @("--batch_size", "8", "--grad_accum", "1")
        $a += $r50 + @("--ffusion", "1", "--tag", "repro_ffusion")
        $a += @("--subset", $subset, "--seed", "$seed")
        $code = Run-Job $name $a
        $launched++
        if ($code -ne 0) { $fail++ }
    }
}

# ---------------- 阶段 C：主方法补 seed（R50-fccf / Ours 各 +2 seed） ----------------
foreach ($subset in $subsets) {
    foreach ($seed in $extraSeeds) {
        $name = "R50-fccf-" + $subset + "-s" + $seed
        $a = $common + $ep100 + @("--batch_size", "8", "--grad_accum", "1")
        $a += $r50 + $fccf + @("--tag", "repro_fccf_r50")
        $a += @("--subset", $subset, "--seed", "$seed")
        $code = Run-Job $name $a
        $launched++
        if ($code -ne 0) { $fail++ }
    }
}
foreach ($subset in $subsets) {
    $ck = Find-Ckpt42 $subset "repro_fccf_r50"
    if (-not $ck) {
        if (-not $DryRun) { Write-Host "[SFT-R50-$subset-extra] no fccf ckpt, skip"; $fail++ }
        $ck = "<fccf-best_model.pth>"
    }
    foreach ($seed in $extraSeeds) {
        $name = "SFT-R50-" + $subset + "-s" + $seed
        $a = $common + @("--max_epochs", "15", "--batch_size", "4", "--grad_accum", "2", "--base_lr", "1e-5")
        $a += $r50 + $fccf + @("--init_ckpt", $ck, "--tag", "sft_r50")
        $a += @("--subset", $subset, "--seed", "$seed")
        $code = Run-Job $name $a
        $launched++
        if ($code -ne 0) { $fail++ }
    }
}

Write-Host "[queue_sft_controls_3090] finished, jobs=$launched failures=$fail"
if ($fail -gt 0) { exit 1 }
