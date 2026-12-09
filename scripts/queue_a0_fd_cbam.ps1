# 2026-12-01：A（FreqDINO FGBR）+ CBAM-only 归因对照，R50+DecoderCup，a0 口径，两库各一臂。
#
# 背景：
#   - FD-FGBR 已有 c2d/SPARC ep150 读数 90.157 / 0.14664 / 0.70797（对照 A0 90.4903 / 0.14473 / 0.70624），
#     但 a0 两库没跑过；本队列补 a0 的 SPARC + Zhongnan。
#   - --cbam 2 = DDBE 去掉 HF/LF/CTX 三支、只留 1×1（零初始化）+ CBAM 的残差；
#     用 BDFR 解码器（--bdfr_v2 1 --bdfr_ddbe 0），与 lapf DDBE 同解码器、同级同位，
#     用来回答「DDBE 的增益是否只来自 CBAM」。
#     新代码：networks/ddbe.py 的 CBAMResidual；冒烟 scripts/smoke_cbam.py。
#
# 四臂（全部 --arch baseline --vit_layers 0，seed 42，bs8 ga1，100 ep，best-val）：
#   A0-R50DC-SPARC-fdfgbr   --fd_fgbr 1
#   A0-R50DC-ZN-fdfgbr      --fd_fgbr 1
#   A0-R50DC-SPARC-cbam     --cbam 1
#   A0-R50DC-ZN-cbam        --cbam 1
#
# 用法：
#   powershell -ExecutionPolicy Bypass -File scripts\queue_a0_fd_cbam.ps1 -DryRun
param(
    [string]$Python = "E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe",
    [string]$Root = "E:\mkl\code\python_code\carotid-artery",
    [switch]$DryRun,
    [string]$Only = ""
)

$ErrorActionPreference = "Continue"
. (Join-Path $PSScriptRoot "queue_priority.ps1")
Set-QueuePriority 2

$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$statusPath = Join-Path $logDir "queue_a0_fd_cbam_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}

$r50 = @("--arch", "baseline", "--vit_layers", "0")
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

function Common() {
    @("train.py", "--dataset", "Carotid",
      "--list_dir", "./lists/lists_official",
      "--recipe", "a0",
      "--seed", "42", "--batch_size", "8", "--grad_accum", "1",
      "--max_epochs", "100", "--eval_test_every", "0")
}

$jobs = @(
    @{ n = "A0-R50DC-SPARC-fdfgbr"; args = (Common) + $r50 + @("--subset", "SPARC",    "--fd_fgbr", "1") },
    @{ n = "A0-R50DC-ZN-fdfgbr";    args = (Common) + $r50 + @("--subset", "Zhongnan", "--fd_fgbr", "1") },
    @{ n = "A0-R50DC-SPARC-cbam";   args = (Common) + $r50 + @("--subset", "SPARC",    "--cbam", "2", "--bdfr_v2", "1", "--bdfr_ddbe", "0") },
    @{ n = "A0-R50DC-ZN-cbam";      args = (Common) + $r50 + @("--subset", "Zhongnan", "--cbam", "2", "--bdfr_v2", "1", "--bdfr_ddbe", "0") }
)

foreach ($job in $jobs) {
    if ($Only -and ($Only -split '[,;\s]+') -notcontains $job.n) { continue }
    while (-not $DryRun -and ((Get-TrainingProcess) -or (Get-OtherQueue))) {
        Write-Host "[$($job.n)] busy, waiting 60s... blocked by: $(Get-BlockReason)"
        Start-Sleep -Seconds 60
    }
    # 当前训练由 manifest supervisor 拉起，两个 job 之间可能只剩几秒空档；
    # 连续 3 分钟无 train.py 再起跑，避免和 supervisor 的下一臂同卡。
    if (-not $DryRun) {
        for ($i = 0; $i -lt 3; $i++) {
            Start-Sleep -Seconds 60
            if ((Get-TrainingProcess) -or (Get-OtherQueue)) {
                Write-Host "[$($job.n)] supervisor/queue active, continue waiting..."
                $i = -1
            }
        }
    }
    Write-Host "[$($job.n)] $Python $($job.args -join ' ')"
    if ($DryRun) { continue }

    $lock = Enter-LaunchLock
    $ts = Get-Date -Format "yyyyMMdd_HHmmss"
    $safe = ($job.n -replace '-', '_').ToLower()
    $jobLog = Join-Path $logDir "${safe}_$ts.log"
    $start = Get-Date
    Push-Location $Root
    & $Python @($job.args) *> $jobLog
    $code = $LASTEXITCODE
    Pop-Location
    $end = Get-Date
    Exit-LaunchLock -LockPath $lock
    $minutes = [math]::Round(($end - $start).TotalMinutes, 1)
    "$($job.n),$start,$end,$minutes,$code,$jobLog" |
        Out-File -FilePath $statusPath -Append -Encoding utf8
    Write-Host "[$($job.n)] end exit=$code ${minutes}min"
}
Write-Host "[a0_fd_cbam] queue finished"
