# 2026-11-27 队列（v2，口径按用户 15:2x 纠正）：完整 TransUNet 上 DDBE / FGR / RHD 十臂，A0 统一协议
#
# 口径纠正说明（重要）
#   v1 用旧口径（SGD 0.01 / ce_dice 0.5+0.5 / 200 ep / lists_Carotid2D）是为了和 TU 现成基线
#   90.32 / 0.1457 / HD 0.64 配对；用户 15:2x 明确「最新统一协议 = AdamW / 100 ep / 验证集选最优」，
#   即项目里的 --recipe a0。按 a0 口径，TU 的 a0 基线**此前零 run**（a0rec 目录里只有 punet/R50 宿主），
#   所以必须补两条基线臂，否则其余八臂没有参照。v1 未起跑，已停（全程只在等卡，未产生任何权重）。
#
# 授权
#   CLAUDE.md 第 18 条把完整 TransUNet（--vit_layers>=1）封存；本次是用户 2026-11-27 明确指派
#   「在 TransUNet 上做 DDBE FGR RHD × {SPARC, Zhongnan}」，故每行命令行写死 --allow_legacy_tu 1，
#   check_backbone_policy.ps1 按「已授权豁免」单列，不静默放过。
#
# 统一协议（--recipe a0 一键点亮，命令行显式项优先；不手写各超参避免漂移）
#   AdamW 1e-4 / wd 0.01 / cosine → 1e-6 / clip_grad 1.0 / 主损失 BCE+Dice 各 1.0 / 100 ep /
#   a0_prep 数据链 / select_val 1（逐 epoch 算 val Dice，最好一轮存 best_model.pth，测试前载入）/
#   lists_official（SPARC 280-70-160、Zhongnan 357-88-191）/ bs8 + ga1（真批 8、不累积）/
#   seed 42（a0 一批的种子，与 3-seed 的 42/317/1029 同源）/ eval_test_every 0（选模靠 val，不靠测试曲线）
#
# 十臂
#   SPARC: 1 基线 / 2 DDBE(lapf,nolf) / 3 FGR(dec 四级) / 4 RHD sym w0.5 I2 / 5 三模块同叠
#   ZN   : 6 基线 / 7 DDBE / 8 FGR / 9 RHD / 10 三叠
#   DDBE 只能 v1（--ddbe 4 --ddbe_hf_op lapf --ddbe_nolf 1）：v2（--bdfr_v2）与 --fgr 硬互斥；
#   RHD 走 --rhd_base bce_dice_sum（A0 基础项之上的 RHD，否则与 0.5CE+0.5Dice 版混目录）；
#   I2 = 「TransUNet 用 ResNet 的配置」。
#
# 已知风险（如实登记）
#   a0 的唯一协议是真批 8；TU 此前只有 bs4+ga2 的旧口径记录，没有 bs8 的显存先例。
#   第 1 臂就是探针：若 bs8 在 12 GB 上 OOM，整队立即停下等指示，不自动降级
#   （bs4+ga2 虽等效批大小相同，但 BN 统计口径变了，不能冒充 a0）。
#
# 判定（出数前定死）
#   与同库 a0 基线成对比较，只报 Dice / ASSD / HD 绝对值与方向；叠加臂额外对「两个单挂里更好的那条」，
#   判断可加还是互覆。单 seed 只作筛选（第 21 条）。
#
# 用法：
#   powershell -ExecutionPolicy Bypass -File scripts\queue_c2d_tu_ddbe_fgr_rhd.ps1 -DryRun
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
Add-Type -Namespace Win32 -Name PowerTuDfr -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
"@
$ES_CONTINUOUS = [uint32]"0x80000000"
$ES_SYSTEM_REQUIRED = [uint32]1
$keepAwake = [uint32]($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)
[Win32.PowerTuDfr]::SetThreadExecutionState($keepAwake) | Out-Null

$logDir = Join-Path $Root "logs\queue"
$modelDir = "E:\mkl\code\python_code\model\TU_Carotid224"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 13

$statusPath = Join-Path $logDir "queue_c2d_tu_ddbe_fgr_rhd_status.csv"
"job,start,end,minutes,exit_code,snapshot,log" | Out-File -FilePath $statusPath -Encoding utf8

# A0 统一协议：全部由 --recipe a0 填充，这里只显式给数据划分/批大小/epoch/种子/选模
$common = @(
    "--dataset", "Carotid", "--list_dir", "./lists/lists_official",
    "--recipe", "a0",
    "--seed", "42", "--batch_size", "8", "--grad_accum", "1",
    "--max_epochs", "100", "--eval_test_every", "0"
)

$tu   = "--arch","baseline","--vit_layers","12","--allow_legacy_tu","1"
$ddbe = "--ddbe","4","--ddbe_hf_op","lapf","--ddbe_nolf","1"
$fgr  = "--fgr","1"
$rhd  = "--loss","rhd","--rhd_base","bce_dice_sum","--rhd_term","sym","--rhd_w","0.5","--rhd_iters","2"

$jobs = @(
    @{ n = "1";  name = "TU-SPARC-a0-base";         sub = "SPARC";    a = @($tu) },
    @{ n = "2";  name = "TU-SPARC-a0-ddbe";         sub = "SPARC";    a = @($tu) + @($ddbe) },
    @{ n = "3";  name = "TU-SPARC-a0-fgr";          sub = "SPARC";    a = @($tu) + @($fgr) },
    @{ n = "4";  name = "TU-SPARC-a0-rhd-I2";       sub = "SPARC";    a = @($tu) + @($rhd) },
    @{ n = "5";  name = "TU-SPARC-a0-ddbe-fgr-rhd"; sub = "SPARC";    a = @($tu) + @($ddbe) + @($fgr) + @($rhd) },
    @{ n = "6";  name = "TU-ZN-a0-base";            sub = "Zhongnan"; a = @($tu) },
    @{ n = "7";  name = "TU-ZN-a0-ddbe";            sub = "Zhongnan"; a = @($tu) + @($ddbe) },
    @{ n = "8";  name = "TU-ZN-a0-fgr";             sub = "Zhongnan"; a = @($tu) + @($fgr) },
    @{ n = "9";  name = "TU-ZN-a0-rhd-I2";          sub = "Zhongnan"; a = @($tu) + @($rhd) },
    @{ n = "10"; name = "TU-ZN-a0-ddbe-fgr-rhd";    sub = "Zhongnan"; a = @($tu) + @($ddbe) + @($fgr) + @($rhd) }
)

if ($Only) {
    $keep = $Only -split '[,;\s]+' | Where-Object { $_ }
    $jobs = @($jobs | Where-Object { $keep -contains $_.n -or $keep -contains $_.name })
    Write-Host "[tudfr] -Only 过滤后剩 $($jobs.Count) 臂：$(($jobs | ForEach-Object { $_.name }) -join ', ')"
}

foreach ($job in $jobs) {
    $lock = $null
    while (-not $DryRun) {
        # 先看卡/队列（可打日志），再抢锁；否则会静默卡在 Enter-LaunchLock 里
        if ((@(Get-TrainingProcess).Count -gt 0) -or (Get-OtherQueue)) {
            Write-Host "[$($job.name)] busy, waiting 60s... blocked by: $(Get-BlockReason)"
            Start-Sleep -Seconds 60
            continue
        }
        $lock = Enter-LaunchLock -TimeoutSec 20
        if (-not $lock) {
            Write-Host "[$($job.name)] lock timeout, retry in 60s... blocked by: $(Get-BlockReason)"
            Start-Sleep -Seconds 60
            continue
        }
        if ((@(Get-TrainingProcess).Count -gt 0) -or (Get-OtherQueue)) {
            Exit-LaunchLock -LockPath $lock; $lock = $null
            Write-Host "[$($job.name)] busy after lock, waiting 60s... blocked by: $(Get-BlockReason)"
            Start-Sleep -Seconds 60
            continue
        }
        if (-not (Wait-GpuQuiet -QuietSec 10)) {
            Exit-LaunchLock -LockPath $lock; $lock = $null
            Write-Host "[$($job.name)] gpu not quiet, waiting 60s... blocked by: $(Get-BlockReason)"
            Start-Sleep -Seconds 60
            continue
        }
        break
    }

    # 快照目录名由 train.py 自己拼（a0 后缀多，手写易漂），这里用「跑前/跑后目录差集」定位
    $before = @(Get-ChildItem -LiteralPath $modelDir -Directory | Select-Object -ExpandProperty Name)
    $argsList = @("train.py") + $common + @("--subset", $job.sub) + $job.a
    Write-Host "[$($job.name)] $Python $($argsList -join ' ')"
    if ($DryRun) { continue }

    $ts = Get-Date -Format "yyyyMMdd_HHmmss"
    $safe = ($job.name -replace '-', '_').ToLower()
    $jobLog = Join-Path $logDir "tu_dfr_a0_${safe}_$ts.log"
    Write-Host "[$($job.name)] log: $jobLog"

    $start = Get-Date
    Push-Location $Root
    & $Python @argsList *> $jobLog
    $code = $LASTEXITCODE
    Pop-Location
    Exit-LaunchLock -LockPath $lock
    $lock = $null
    $end = Get-Date
    $minutes = [math]::Round(($end - $start).TotalMinutes, 1)

    $after = @(Get-ChildItem -LiteralPath $modelDir -Directory | Select-Object -ExpandProperty Name)
    $newDirs = @($after | Where-Object { $before -notcontains $_ })
    $snapName = if ($newDirs.Count -ge 1) { ($newDirs | Select-Object -First 1) } else { "" }
    "$($job.n)_$($job.name),$start,$end,$minutes,$code,$snapName,$jobLog" |
        Out-File -FilePath $statusPath -Append -Encoding utf8
    Write-Host "[$($job.name)] end exit=$code ${minutes}min snapshot=$snapName"

    if ($code -ne 0) {
        # OOM / 崩溃一律停下等指示：不自动降级批大小（BN 口径会变，不能冒充 a0）
        Write-Host "[stop] $($job.name) 非零退出（exit=$code），队列停止，请看 $jobLog"
        [Win32.PowerTuDfr]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null
        break
    }
}
[Win32.PowerTuDfr]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null
Write-Host "[tudfr] queue finished"
