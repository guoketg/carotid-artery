# 我们方法（FCCF + SFT）的复现队列（新机器 RTX 3090，单卡串行，2026-12-10）。
#
# 2026-12-10 用户确认：对比方法（U-Net / UNet++ 等）直接复用研究生已跑的 88.4% 配置结果，
# 本机只重跑我们论文的方法：FCCF 阶段一（s42）+ 3 次 15 epoch SFT 微调。
#
# 协议：研究生 A0 配方 + 研究生划分 + best-val 选模。
#   --recipe a0（AdamW lr1e-4 / wd0.01 / cosine->1e-6 / clip1.0 / bce_dice_sum / 100ep / a0_prep）
#   --list_dir ./lists/lists_official（SPARC 280/70/160，Zhongnan 357/88/191）
#   U-Net 走研究生配置：--unet_base 32 + bs16 + ga1；R50 走论文 bs8 + ga1。
#   SFT：lr1e-5、15 epoch；U-Net bs8+ga1，R50 bs4+ga2；三次微调均从 s42 FCCF 初始化。
#
# 用法：
#   powershell -ExecutionPolicy Bypass -File scripts\queue_repro_paper_3090.ps1 -DryRun
#   powershell -ExecutionPolicy Bypass -File scripts\queue_repro_paper_3090.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\queue_repro_paper_3090.ps1 -OnlyStage1
#   powershell -ExecutionPolicy Bypass -File scripts\queue_repro_paper_3090.ps1 -OnlySft
param(
    [string]$Python = "",
    [string]$Root = "",
    [string]$DataRoot = "H:\zc\SPARC\SPARC",
    [string]$Only = "",
    [switch]$OnlyStage1,
    [switch]$OnlySft,
    [switch]$DryRun
)
$ErrorActionPreference = "Continue"
if (-not $Root) { $Root = Split-Path -Parent $PSScriptRoot }
if (-not $Python) { $Python = Join-Path $Root "venv\Scripts\python.exe" }
$ModelRoot = Join-Path (Split-Path -Parent $Root) "model\TU_Carotid224"
$logDir = Join-Path $Root "logs\queue"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$statusPath = Join-Path $logDir "queue_repro_paper_3090_status.csv"
if (-not (Test-Path $statusPath)) {
    "job,start,end,minutes,exit_code,log" | Out-File -FilePath $statusPath -Encoding utf8
}
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

$done = @{}
try {
    Import-Csv -Path $statusPath | ForEach-Object {
        if ($_.job -and $_.exit_code -eq "0") { $done[$_.job] = $true }
    }
} catch {}

$sel = @()
if ($Only) { $sel = $Only -split '[,;\s]+' }
function Selected([string]$key) {
    if ($sel.Count -eq 0) { return $true }
    return ($sel -contains $key)
}

$common = @(
    "train.py", "--dataset", "Carotid",
    "--list_dir", "./lists/lists_official",
    "--root_path", $DataRoot,
    "--recipe", "a0", "--img_size", "224", "--num_workers", "1",
    "--eval_test_every", "0"
)
$seeds = @(42, 317, 1029)
$subsets = @("SPARC", "Zhongnan")
$fccf = @("--fgr", "1", "--fgr_pos", "dec", "--fgr_mode", "whole", "--fgr_cross", "1", "--fgr_band", "split")
$r50 = @("--arch", "baseline", "--vit_layers", "0")
$unet64 = @("--arch", "unet", "--unet_style", "plain", "--unet_base", "64")
$ep100 = @("--max_epochs", "100")

function Wait-TrainQuiet {
    if ($DryRun) { return }
    while ($true) {
        $p = Get-CimInstance Win32_Process -Filter "name='python.exe'" -ErrorAction SilentlyContinue |
             Where-Object { $_.CommandLine -match 'train\.py' }
        if (-not $p) { return }
        Write-Host "[queue] another train.py is running, waiting 60s..."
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
    $line = "$name,$start,$end,$min,$code,$log"
    $line | Out-File -FilePath $statusPath -Append -Encoding utf8
    Write-Host "[$name] end exit=$code ${min}min log=$log"
    return $code
}

function Find-Ckpt([int]$seed, [string]$subset, [string]$archKey) {
    if (-not (Test-Path $ModelRoot)) { return $null }
    $pat = "_s" + $seed + "_" + $subset + "_"
    $all = Get-ChildItem $ModelRoot -Directory -ErrorAction SilentlyContinue
    $cands = @()
    foreach ($d in $all) {
        if ($d.Name.Contains($pat) -and $d.Name.Contains("fgrcsp")) { $cands += $d }
    }
    $pick = @()
    foreach ($d in $cands) {
        if ($archKey -eq "r50") {
            if ($d.Name.Contains("vitL0") -and $d.Name.Contains("repro_fccf_r50")) { $pick += $d }
        } else {
            if ($d.Name.Contains("_punet_c32") -and $d.Name.Contains("repro_fccf_u32")) { $pick += $d }
        }
    }
    if ($pick.Count -eq 0) { return $null }
    $d = $pick | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    $ck = Join-Path $d.FullName "best_model.pth"
    if (Test-Path $ck) { return $ck }
    return $null
}

$fail = 0

# ---------------- 阶段一：对比方法（CSV 未覆盖的部分，3 seed） ----------------
if (-not $OnlySft) {
    $cmp = @()
    $cmp += ,@("R50-deeplab", ($common + $ep100 + @("--batch_size", "8", "--grad_accum", "1") + @("--arch", "deeplabv3p", "--deeplab_os", "8", "--tag", "repro_deeplab")))
    $cmp += ,@("R50-bdfr",    ($common + $ep100 + @("--batch_size", "8", "--grad_accum", "1") + $r50 + @("--bdfr_v2", "1", "--tag", "repro_bdfr")))
    $cmp += ,@("UNet-base",   ($common + $ep100 + @("--batch_size", "16", "--grad_accum", "1", "--arch", "unet", "--unet_style", "plain", "--unet_base", "32", "--tag", "repro_u32_unet")))
    $cmp += ,@("UNet-unetpp", ($common + $ep100 + @("--batch_size", "16", "--grad_accum", "1", "--arch", "unetpp", "--unet_base", "32", "--tag", "repro_u32_unetpp")))
    $cmp += ,@("UNet-xnet",   ($common + $ep100 + @("--batch_size", "16", "--grad_accum", "1", "--arch", "xnet", "--unet_base", "32", "--tag", "repro_u32_xnet")))
    $cmp += ,@("UNet-goblet", ($common + $ep100 + @("--batch_size", "16", "--grad_accum", "1", "--arch", "gobletnet", "--unet_base", "32", "--tag", "repro_u32_goblet")))
    $cmp += ,@("UNet-fdf",    ($common + $ep100 + @("--batch_size", "16", "--grad_accum", "1", "--arch", "fdfunet", "--fdfunet_variant", "full", "--unet_base", "32", "--tag", "repro_u32_fdf")))
    foreach ($job in $cmp) {
        if (-not (Selected $job[0])) { continue }
        foreach ($subset in $subsets) {
            foreach ($seed in $seeds) {
                $argList = $job[1] + @("--subset", $subset, "--seed", "$seed")
                $code = Run-Job ($job[0] + "-" + $subset + "-s" + $seed) $argList
                if ($code -ne 0) { $fail++ }
            }
        }
    }

    if (Selected "R50-fccf") {
        $r50f = $common + $ep100 + @("--batch_size", "8", "--grad_accum", "1")
        $r50f += $r50 + $fccf + @("--tag", "repro_fccf_r50")
        foreach ($subset in $subsets) {
            foreach ($seed in $seeds) {
                $argList = $r50f + @("--subset", $subset, "--seed", "$seed")
                $code = Run-Job ("R50-fccf-" + $subset + "-s" + $seed) $argList
                if ($code -ne 0) { $fail++ }
            }
        }
    }
    if (Selected "UNet-fccf") {
        $u32 = $common + $ep100 + @("--batch_size", "16", "--grad_accum", "1")
        $u32 += @("--arch", "unet", "--unet_style", "plain", "--unet_base", "32")
        $u32 += $fccf + @("--tag", "repro_fccf_u32")
        foreach ($subset in $subsets) {
            foreach ($seed in $seeds) {
                $argList = $u32 + @("--subset", $subset, "--seed", "$seed")
                $code = Run-Job ("UNet-fccf-" + $subset + "-s" + $seed) $argList
                if ($code -ne 0) { $fail++ }
            }
        }
    }
}

# ---------------- 阶段二：SFT ----------------
if (-not $OnlyStage1) {
    if (Selected "SFT-R50") {
        foreach ($subset in $subsets) {
            foreach ($seed in $seeds) {
                $ck = Find-Ckpt 42 $subset "r50"
                if (-not $ck) {
                    if (-not $DryRun) { Write-Host "[SFT-R50-$subset-s$seed] no fccf ckpt, skip"; $fail++; continue }
                    $ck = "<fccf-best_model.pth>"
                }
                $a = $common + @("--max_epochs", "15", "--batch_size", "4", "--grad_accum", "2", "--base_lr", "1e-5")
                $a += $r50 + @("--allow_legacy_tu", "1") + $fccf
                $a += @("--init_ckpt", $ck, "--tag", "sft_r50")
                $a += @("--subset", $subset, "--seed", "$seed")
                $code = Run-Job ("SFT-R50-" + $subset + "-s" + $seed) $a
                if ($code -ne 0) { $fail++ }
            }
        }
    }
    if (Selected "SFT-UNet") {
        foreach ($subset in $subsets) {
            $ck = Find-Ckpt 42 $subset "unet"
            if (-not $ck) {
                if (-not $DryRun) { Write-Host "[SFT-UNet-$subset] no fccf ckpt, skip"; $fail++; continue }
                $ck = "<fccf-best_model.pth>"
            }
            foreach ($seed in $seeds) {
                $a = $common + @("--max_epochs", "15", "--batch_size", "8", "--grad_accum", "1", "--base_lr", "1e-5")
                $a += @("--arch", "unet", "--unet_style", "plain", "--unet_base", "32")
                $a += $fccf + @("--init_ckpt", $ck, "--tag", "sft_u32")
                $a += @("--subset", $subset, "--seed", "$seed")
                $code = Run-Job ("SFT-UNet-" + $subset + "-s" + $seed) $a
                if ($code -ne 0) { $fail++ }
            }
        }
    }
}

Write-Host "[queue_repro_paper_3090] finished, failures=$fail"
if ($fail -gt 0) { exit 1 }
