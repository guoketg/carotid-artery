# 3090 消融实验结果汇总

> 本文件按 `docs/queue_3090_ablation.md` 的要求生成，全部读数为 **RTX 3090 本机**运行结果，
> 指标为 DSC(%) / ASSD / HD(完整 Hausdorff) / |ΔArea|(mm²)，均以 **3 个随机种子（s42/317/1029）的均值 ± 标准差**报告。
> 训练口径：`--arch unet --unet_style plain --unet_base 32`、A0 配方、100 epoch、bs16 + ga1、官方划分、按验证集 Dice 选模、单阶段（不叠 SFT）。
>
> 状态：**进行中**。队列于 2026-12-18 21:44 启动，剩余 6 个配置 × 6 次 = 36 次训练串行，约 8 小时，预计 2026-12-19 05:30 前后全部收口。
> 已完成的 A1 / A2 / A4 直接复用同一台 3090、同一口径的既有 3-seed 运行（快照见文末），不重复训练。

## 表 1　总体模块消融（FCCF × DMADR，含参数匹配对照）

| 编号 | 方法 | 参数量 | 数据集 | DSC (%) | ASSD | HD | \|ΔArea\| |
|---|---|---|---|---|---|---|---|
| A1 | U-Net 基线（`std`，无 FCCF） | 7.24 M | SPARC | 88.06 ± 0.56 | 0.186 ± 0.011 | 0.923 ± 0.046 | 2.96 ± 0.68 |
| A1 | 同上 | | Zhongnan | 90.46 ± 0.05 | 0.152 ± 0.001 | 0.687 ± 0.018 | 1.77 ± 0.13 |
| A2 | U-Net + FCCF | 7.94 M | SPARC | 89.98 ± 0.02 | 0.157 ± 0.004 | 0.820 ± 0.077 | 2.02 ± 0.08 |
| A2 | 同上 | | Zhongnan | 91.49 ± 0.05 | 0.134 ± 0.000 | 0.566 ± 0.008 | 1.66 ± 0.11 |
| A3 | U-Net + DMADR（无 FCCF） | 9.20 M | SPARC | 运行中 | | | |
| A3 | 同上 | | Zhongnan | 运行中 | | | |
| A4 | **U-Net + DMADR + FCCF（完整方法）** | 9.89 M | SPARC | **90.35 ± 0.22** | **0.149 ± 0.005** | **0.738 ± 0.027** | 2.10 ± 0.18 |
| A4 | 同上 | | Zhongnan | **91.76 ± 0.06** | **0.131 ± 0.002** | 0.569 ± 0.035 | **1.53 ± 0.03** |
| A5 | U-Net + pwres + FCCF（参数匹配对照） | 8.45 M | SPARC | 运行中 | | | |
| A5 | 同上 | | Zhongnan | 运行中 | | | |

参数匹配说明：pwres = 标准 3×3 主路 + 零初始化 1×1 残差支路，参数量（8.45 M）与 DMA+FCCF（8.49 M）基本一致，用于区分“多尺度方向支路”与“仅增加 1×1 参数”的贡献。

## 表 2　DMADR 内部结构消融（**均不带 FCCF**）

| 编号 | 变体 | 参数 | 数据集 | DSC (%) | ASSD | HD | \|ΔArea\| |
|---|---|---|---|---|---|---|---|
| B0 | 标准 U-Net（= A1） | 7.24 M | SPARC | 88.06 ± 0.56 | 0.186 ± 0.011 | 0.923 ± 0.046 | 2.96 ± 0.68 |
| B0 | 同上 | | Zhongnan | 90.46 ± 0.05 | 0.152 ± 0.001 | 0.687 ± 0.018 | 1.77 ± 0.13 |
| B1 | DRDAC 原始块（单 rate=3、各向同性） | 9.18 M | SPARC | 运行中 | | | |
| B1 | 同上 | | Zhongnan | 运行中 | | | |
| B2 | DMADR 去内残差 | 9.20 M | SPARC | 运行中 | | | |
| B2 | 同上 | | Zhongnan | 运行中 | | | |
| B3 | DMADR 去外层 concat+1×1 融合 | 7.97 M | SPARC | 运行中 | | | |
| B3 | 同上 | | Zhongnan | 运行中 | | | |
| B4 | DMADR 方向支路换各向同性三支路 | 9.21 M | SPARC | 运行中 | | | |
| B4 | 同上 | | Zhongnan | 运行中 | | | |
| B5 | DMADR 完整（= A3，无 FCCF） | 9.20 M | SPARC | 运行中 | | | |
| B5 | 同上 | | Zhongnan | 运行中 | | | |

## 已完成的显著性检验（Dice，逐病例配对 Wilcoxon）

| 对比 | 数据集 | 单 seed p（s42 / s317 / s1029） | 3 seed 合并（n=480 / 573） |
|---|---|---|---|
| A4 vs A2（DMADR+FCCF vs FCCF） | SPARC | 0.267 / 0.250 / 0.0013 | +0.37，**p = 0.0022** |
| A4 vs A2 | Zhongnan | 0.066 / 0.031 / 0.048 | +0.27，**p = 0.00059** |

## 运行与复现

- 队列脚本：`scripts/queue_ab3090.ps1`（只跑剩余 6 个配置；A1/A2/A4 复用既有快照）
- 单配置命令模板：

```bash
python train.py --dataset Carotid --list_dir ./lists/lists_official --root_path H:\zc\SPARC\SPARC \
  --recipe a0 --img_size 224 --num_workers 1 --eval_test_every 0 --max_epochs 100 \
  --batch_size 16 --grad_accum 1 --arch unet --unet_style plain --unet_base 32 \
  --enc_conv <std|pwres|drdac|dmadr|dmadr_noinner|dmadr_nofuse|dmadr_iso> \
  --dec_conv std --subset <SPARC|Zhongnan> --seed <42|317|1029> --tag ab3090_<variant> \
  [--fgr 1 --fgr_pos dec --fgr_mode whole --fgr_cross 1 --fgr_band split]
```

- 日志：`logs/queue/ab3090_<variant>_<subset>_s<seed>.log`，进度表 `logs/queue/queue_ab3090_status.csv`
- 快照目录（含 `metrics.csv`，表头 `case,dice,assd,hd95,hd,delta_area,iou,recall,precision`）：

| 编号 | 目录匹配模式（`C:\Users\dell\Downloads\model\TU_Carotid224`） |
|---|---|
| A1 | `*_epo100_bs16_*_s{seed}_{ds}_lbcedicesum_punet_c32_repro_u32_unet_*` |
| A2 | `*_epo100_bs16_*_s{seed}_{ds}_fgrcsp_lbcedicesum_punet_c32_repro_fccf_u32_*` |
| A3 / B5 | `*_epo100_bs16_*_s{seed}_{ds}_lbcedicesum_punet_c32_ecdmadr_ab3090_dmadr_nofccf_*` |
| A4 | `*_epo100_bs16_*_s{seed}_{ds}_fgrcsp_lbcedicesum_punet_c32_ecdmadr_dmadrfccf_u32_*` |
| A5 | `*_epo100_bs16_*_s{seed}_{ds}_fgrcsp_lbcedicesum_punet_c32_ecpwres_ab3090_pwres_fccf_*` |
| B1 | `*_epo100_bs16_*_s{seed}_{ds}_lbcedicesum_punet_c32_ecdrdac_ab3090_drdac_nofccf_*` |
| B2 | `*_epo100_bs16_*_s{seed}_{ds}_lbcedicesum_punet_c32_ecdmadr_noinner_ab3090_noinner_nofccf_*` |
| B3 | `*_epo100_bs16_*_s{seed}_{ds}_lbcedicesum_punet_c32_ecdmadr_nofuse_ab3090_nofuse_nofccf_*` |
| B4 | `*_epo100_bs16_*_s{seed}_{ds}_lbcedicesum_punet_c32_ecdmadr_iso_ab3090_iso_nofccf_*` |

## 初步判读（仅基于已完成的 A1 / A2 / A4）

1. **FCCF 与 DMADR 的增益可叠加**：SPARC 88.06 → 89.98（+FCCF，+1.92）→ 90.35（+DMADR，再 +0.37）；Zhongnan 90.46 → 91.49（+FCCF，+1.03）→ 91.76（再 +0.27）。主要收益来自 FCCF，DMADR 是稳定的二次增量。
2. **DMADR 的作用位置不同**：SPARC 上 HD 从 0.820 降到 0.738（−0.082，约 10%），是四项里改善最明显的一项；Zhongnan 上 HD 基本持平（0.569 对 0.566），但面积误差从 1.66 降到 1.53（最低）。说明方向性支路补的是边界上下文，在边界更难的数据集上更起作用。
3. **需要 A3 才能做干净的两因素分解**：目前缺“DMADR 不带 FCCF”的读数，2×2 表（无/有 × 无/有）还差一格，故 DMADR 的独立贡献与交互项都还不能定量；A5 用来排除“增益只是参数量”这一解释。二者在队列最前面。
4. 待 A3/A5/B1–B4 收口后，本文件会被自动补全为完整两张表，并补（i）A5 与 A3+A4 的参数匹配对照、（ii）B1–B4 对 B5 的结构消融差值、（iii）各配对 Wilcoxon 结果。
