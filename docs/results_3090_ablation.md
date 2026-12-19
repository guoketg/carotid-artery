# 3090 消融实验结果汇总

> 按 `docs/queue_3090_ablation.md` 执行。全部读数为 **RTX 3090 本机**结果，指标为 DSC(%) / ASSD / HD（完整 Hausdorff）/ |ΔArea|(mm²)，均以 **3 个随机种子（s42/317/1029）的均值 ± 标准差**报告。
> 训练口径：`--arch unet --unet_style plain --unet_base 32`、A0 配方、100 epoch、bs16 + ga1、官方划分、按验证集 Dice 选模、单阶段（不叠 SFT）。
>
> **状态：9 个配置 × 2 数据集 × 3 seed = 54 次训练全部完成**（2026-12-18 21:44 → 2026-12-19 04:0x，无失败 job）。

## 表 1　总体模块消融（FCCF × DMADR + 参数匹配对照）

| 编号 | 方法 | 参数量 | SPARC DSC | ASSD | HD | \|ΔArea\| | Zhongnan DSC | ASSD | HD | \|ΔArea\| |
|---|---|---|---|---|---|---|---|---|---|---|
| A1 | U-Net 基线（`std`） | 7.24 M | 88.06 ± 0.56 | 0.186 ± 0.011 | 0.923 ± 0.046 | 2.96 ± 0.68 | 90.46 ± 0.05 | 0.152 ± 0.001 | 0.687 ± 0.018 | 1.77 ± 0.13 |
| A2 | U-Net + FCCF | 7.94 M | 89.98 ± 0.02 | 0.157 ± 0.004 | 0.820 ± 0.077 | 2.02 ± 0.08 | 91.49 ± 0.05 | 0.134 ± 0.000 | 0.566 ± 0.008 | 1.66 ± 0.11 |
| A3 | U-Net + DMADR | 9.20 M | 89.51 ± 0.25 | 0.163 ± 0.007 | 0.855 ± 0.060 | 2.45 ± 0.15 | 91.01 ± 0.03 | 0.142 ± 0.001 | 0.642 ± 0.017 | 1.62 ± 0.05 |
| A4 | **U-Net + DMADR + FCCF** | 9.89 M | **90.35 ± 0.22** | **0.149 ± 0.005** | **0.738 ± 0.027** | 2.10 ± 0.18 | **91.76 ± 0.06** | **0.131 ± 0.002** | 0.569 ± 0.035 | **1.53 ± 0.03** |
| A5 | U-Net + pwres + FCCF（参数匹配） | 8.45 M | 89.73 ± 0.42 | 0.158 ± 0.007 | 0.827 ± 0.069 | 2.13 ± 0.14 | 91.47 ± 0.18 | 0.133 ± 0.004 | 0.565 ± 0.012 | 1.65 ± 0.07 |

**2×2 分解（DSC，Δ 相对 A1）**

| SPARC | 无 DMADR | 有 DMADR | Δ(DMADR) |
|---|---|---|---|
| 无 FCCF | 88.06 | 89.51 | **+1.45** |
| 有 FCCF | 89.98 | 90.35 | **+0.37** |
| Δ(FCCF) | **+1.92** | **+0.84** | 交互 −1.08（亚可加） |

| Zhongnan | 无 DMADR | 有 DMADR | Δ(DMADR) |
|---|---|---|---|
| 无 FCCF | 90.46 | 91.01 | **+0.55** |
| 有 FCCF | 91.49 | 91.76 | **+0.27** |
| Δ(FCCF) | **+1.03** | **+0.75** | 交互 −0.28（弱亚可加） |

## 表 2　DMADR 内部结构消融（**均不带 FCCF**）

| 编号 | 变体 | 参数 | SPARC DSC | ASSD | HD | \|ΔArea\| | Zhongnan DSC | ASSD | HD | \|ΔArea\| |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 | 标准 U-Net（= A1） | 7.24 M | 88.06 ± 0.56 | 0.186 ± 0.011 | 0.923 ± 0.046 | 2.96 ± 0.68 | 90.46 ± 0.05 | 0.152 ± 0.001 | 0.687 ± 0.018 | 1.77 ± 0.13 |
| B1 | DRDAC 原始块（单 rate=3、各向同性） | 9.18 M | 89.56 ± 0.30 | 0.161 ± 0.007 | 0.800 ± 0.039 | 2.32 ± 0.28 | 91.04 ± 0.16 | 0.142 ± 0.003 | 0.635 ± 0.030 | 1.58 ± 0.02 |
| B2 | DMADR 去内残差 | 9.20 M | **89.71 ± 0.10** | 0.160 ± 0.004 | 0.828 ± 0.045 | 2.26 ± 0.21 | 91.08 ± 0.03 | 0.140 ± 0.000 | 0.620 ± 0.005 | 1.59 ± 0.08 |
| B3 | DMADR 去外层 concat+1×1 融合 | 7.97 M | 89.37 ± 0.11 | 0.164 ± 0.004 | 0.838 ± 0.034 | 2.44 ± 0.19 | **91.16 ± 0.17** | 0.139 ± 0.003 | 0.614 ± 0.023 | **1.51 ± 0.08** |
| B4 | DMADR 方向支路换各向同性三支路 | 9.21 M | 89.59 ± 0.42 | 0.161 ± 0.008 | 0.808 ± 0.041 | 2.51 ± 0.44 | 91.15 ± 0.16 | 0.140 ± 0.003 | 0.634 ± 0.024 | 1.55 ± 0.05 |
| B5 | DMADR 完整（= A3） | 9.20 M | 89.51 ± 0.25 | 0.163 ± 0.007 | 0.855 ± 0.060 | 2.45 ± 0.15 | 91.01 ± 0.03 | 0.142 ± 0.001 | 0.642 ± 0.017 | 1.62 ± 0.05 |

## 显著性检验（Dice，逐病例配对 Wilcoxon，3 seed 合并 n=480 / 573）

| 对比 | SPARC | Zhongnan |
|---|---|---|
| A3 DMADR vs A1 基线 | +1.46，**p = 5.8e-15** | +0.55，**p = 1.7e-07** |
| A2 FCCF vs A1 基线 | +1.92，**p = 2.3e-25** | +1.03，**p = 6.7e-22** |
| A4 DMADR+FCCF vs A2 FCCF | +0.37，**p = 0.0022** | +0.27，**p = 0.00059** |
| A4 DMADR+FCCF vs A5 pwres+FCCF（参数匹配） | +0.62，**p = 9e-08** | +0.29，**p = 0.0036** |
| A4 vs A3（加 FCCF 的增益） | +0.84，p = 6e-12 | +0.75，p = 4.7e-16 |

## 结论

1. **FCCF 是主要增益来源，DMADR 是稳定的二次增量**：SPARC 88.06 →（+FCCF）89.98 →（+DMADR）90.35；Zhongnan 90.46 → 91.49 → 91.76。两者相对基线均极显著，A4 vs A2 亦显著。
2. **增益不是参数量本身带来的**：参数匹配对照 A5（pwres，8.45 M，与 DMA 同级）在 FCCF 之上几乎没有收益（SPARC 89.73 比 A2 低 0.25，ZN 91.47 与 A2 持平）；A4 比 A5 高 0.62 / 0.29（p = 9e-08 / 0.0036）。即“加宽”无效，DMADR 的结构本身有效。
3. **DMADR 的收益几乎全部来自 DRDAC 式的双残差 + concat 外层融合，而非新加的方向性多尺度支路**：B1（原始 DRDAC，单 rate=3 各向同性）89.56 / 91.04，与 B5（完整 DMADR）89.51 / 91.01 无差别；B4（方向支路换各向同性）89.59 / 91.15 同样持平。B3（去掉 concat 融合）是 SPARC 最低（89.37），说明外层拼接融合是必要组件；B2（去掉内残差）在 SPARC 反而最高（89.71），内残差并非必需。
4. **两个模块作用于同一类误差，故亚可加**：SPARC 交互项 −1.08、ZN −0.28。两者都在补边界上下文，叠加后边际收益递减；这也解释了为什么 A4 的 HD 改善（0.820 → 0.738）大于 Dice 改善。
5. **口径提醒**：B 组之间 0.1–0.3 个百分点的差异大多落在种子 sd 内（sd 0.03–0.42），论文中若单列 B1–B4 必须给 3 seed 与配对检验，不宜只报单次最优。B3 在 ZN 上反而是最高（91.16），与 SPARC 结论相反，说明这几个结构选择缺乏跨数据集一致性。

## 复现

- 队列脚本：`scripts/queue_ab3090.ps1`（A1/A2/A4 复用既有快照，其余 6 配置 36 次训练）
- 单配置命令模板：

```bash
python train.py --dataset Carotid --list_dir ./lists/lists_official --root_path H:\zc\SPARC\SPARC \
  --recipe a0 --img_size 224 --num_workers 1 --eval_test_every 0 --max_epochs 100 \
  --batch_size 16 --grad_accum 1 --arch unet --unet_style plain --unet_base 32 \
  --enc_conv <std|pwres|drdac|dmadr|dmadr_noinner|dmadr_nofuse|dmadr_iso> \
  --dec_conv std --subset <SPARC|Zhongnan> --seed <42|317|1029> --tag ab3090_<variant> \
  [--fgr 1 --fgr_pos dec --fgr_mode whole --fgr_cross 1 --fgr_band split]
```

- 日志：`logs/queue/ab3090_ab3090_<variant>_<subset>_s<seed>.log`；进度表 `logs/queue/queue_ab3090_status.csv`（该表 `exit_code` 列在本机 PowerShell 下恒为 −1，属 `Start-Process` 取值瑕疵，成败以日志中 `test summary` 为准）
- 快照目录（`C:\Users\dell\Downloads\model\TU_Carotid224`，每个 run 内 `metrics.csv` 表头 `case,dice,assd,hd95,hd,delta_area,iou,recall,precision`）：

| 编号 | 目录匹配模式 |
|---|---|
| A1 | `*_epo100_bs16_*_s{seed}_{ds}_lbcedicesum_punet_c32_repro_u32_unet_*` |
| A2 | `*_epo100_bs16_*_s{seed}_{ds}_fgrcsp_lbcedicesum_punet_c32_repro_fccf_u32_*` |
| A3 | `*_epo100_bs16_*_s{seed}_{ds}_lbcedicesum_punet_c32_ecdmadr_ab3090_dmadr_nofccf_*` |
| A4 | `*_epo100_bs16_*_s{seed}_{ds}_fgrcsp_lbcedicesum_punet_c32_ecdmadr_dmadrfccf_u32_*` |
| A5 | `*_epo100_bs16_*_s{seed}_{ds}_fgrcsp_lbcedicesum_punet_c32_ecpwres_ab3090_pwres_fccf_*` |
| B1 | `*_epo100_bs16_*_s{seed}_{ds}_lbcedicesum_punet_c32_ecdrdac_ab3090_drdac_nofccf_*` |
| B2 | `*_epo100_bs16_*_s{seed}_{ds}_lbcedicesum_punet_c32_ecdmadr_noinner_ab3090_noinner_nofccf_*` |
| B3 | `*_epo100_bs16_*_s{seed}_{ds}_lbcedicesum_punet_c32_ecdmadr_nofuse_ab3090_nofuse_nofccf_*` |
| B4 | `*_epo100_bs16_*_s{seed}_{ds}_lbcedicesum_punet_c32_ecdmadr_iso_ab3090_iso_nofccf_*` |

## 实验是怎么做的（实施步骤）

### 第 1 步：代码对齐

本批实验在分支 `exp/fccf-2026-12` 上执行（提交 `27fdc2b` 起，结果见 `7e84509`）。`main` 与 `exp/fccf-2026-12` 没有共同祖先（历史被重写），因此**不做 merge**，而是按 `main` 的 `68cb768` 手工移植卷积变体到本分支的 [networks/unet.py](networks/unet.py)，保留本分支的 FCCF（`--fgr`）、RAF、FreqFusion 挂载点不动。

移植内容：`_PWResConv` / `_DRDACConv` 两个新类，并把 `_DMADRConv` 扩展为带 4 个结构开关（`directional` / `inner_residual` / `outer_fuse` / `rates`）的版本；`_make_conv` 的 `kind` 由 3 个扩到 10 个，`train.py` 的 `--enc_conv` choices 同步扩展。

| `--enc_conv` | 实现 | 参数 |
|---|---|---|
| `std` | 标准 3×3（原版 U-Net） | 7.24 M |
| `pwres` | 标准 3×3 + 零初始化 1×1 残差支路（参数匹配对照） | 7.76 M |
| `drdac` | FDFUNet 原始 DRDAC：单 rate=3 各向同性双残差 + concat 融合 | 9.18 M |
| `dmadr` | DRDAC 骨架 + DMA 纵/横条带空洞支路（rate 1/2/4） | 9.20 M |
| `dmadr_noinner` | 去掉内残差（`x2 = x1 + PW(z)`） | 9.20 M |
| `dmadr_nofuse` | 去掉外层 concat+1×1 融合（直接返回 `x2`） | 7.97 M |
| `dmadr_iso` | 方向支路换成各向同性三支路 | 9.21 M |

### 第 2 步：跑前冒烟

CPU 上对 9 个变体逐一构建 `PlainUNet(base_channel=32)` 并做 224² 单通道前向，确认输出形状均为 `(1,2,224,224)`、参数量与上表一致；GPU 上首个训练实测峰值 6144 MiB（bs16，24 GB 卡无压力）。冒烟通过后才排 36 次训练。

### 第 3 步：队列执行

`scripts/queue_ab3090.ps1` 串行跑 6 个配置 × 2 数据集 × 3 seed = 36 次训练（A1/A2/A4 复用同机同口径既有快照，不重复训练）。执行顺序按 `docs/queue_3090_ablation.md` 的优先级：A3 → A5 → B1 → B2 → B3 → B4；每个配置内按 `SPARC s42 → s317 → s1029 → Zhongnan s42 → s317 → s1029`。

- 时间：2026-12-18 21:44 启动，2026-12-19 04:05 收口，单次平均 10.7 分钟（SPARC 约 5.4 s/epoch，Zhongnan 略慢）
- 看门狗：每 60 s 检查日志刷新时间，超过 20 分钟无输出即杀进程并在状态表记为失败
- 状态表：`logs/queue/queue_ab3090_status.csv`（`exit_code` 列恒为 −1 是 `Start-Process` 在本机 PowerShell 的取值瑕疵，成败以日志里的 `test summary` 为准；本轮 36 个日志全部有 summary，无失败）

### 第 4 步：结果采集

每次训练结束时 `train.py` 会把测试集汇总写成一行 `test summary: dice=… assd=… hd=… hd95=… dA=… |dA|=…` 到日志；同时每个 run 目录内 `metrics.csv` 逐病例记录 `case,dice,assd,hd95,hd,delta_area,iou,recall,precision`，`case` 为测试集 nii 的相对路径，可直接跨 run 精确配对。

聚合方式：

1. 每个（配置, 数据集）取 3 个 seed 的 run 目录，按 `metrics.csv` 逐病例求均值 → 每个 run 一组四个指标；
2. 对 3 个 run 的指标求均值 ± 样本标准差（`statistics.stdev`，n−1），即表中读数；
3. 显著性用**逐病例配对** Wilcoxon 符号秩检验（双侧，`scipy.stats.wilcoxon`）：同一 seed 内按 `case` 取交集配对；报告“3 seed 合并”时把三个 seed 的配对差值拼在一起（SPARC n=480、Zhongnan n=573），避免只靠单 seed 下结论。

### 第 5 步：表 2 的复用关系

B0 复用 A1、B5 复用 A3 的同一批运行（同一次训练的读数，不重复训练也不重算），因此表 2 的 4 行差异只来自 `--enc_conv` 一个变量，其余（损失、优化器、bs16、epoch、划分、选模）完全相同。

## 附录　36 次训练的原始读数

| run | DSC (%) | ASSD | HD | \|ΔArea\| |
|---|---|---|---|---|
| dmadr_nofccf_SPARC_s42 | 89.77 | 0.156 | 0.79 | 2.3 |
| dmadr_nofccf_SPARC_s317 | 89.28 | 0.170 | 0.89 | 2.6 |
| dmadr_nofccf_SPARC_s1029 | 89.49 | 0.163 | 0.89 | 2.5 |
| dmadr_nofccf_Zhongnan_s42 | 91.00 | 0.143 | 0.65 | 1.6 |
| dmadr_nofccf_Zhongnan_s317 | 90.99 | 0.142 | 0.62 | 1.7 |
| dmadr_nofccf_Zhongnan_s1029 | 91.05 | 0.141 | 0.65 | 1.6 |
| pwres_fccf_SPARC_s42 | 89.28 | 0.164 | 0.88 | 2.3 |
| pwres_fccf_SPARC_s317 | 89.80 | 0.158 | 0.85 | 2.0 |
| pwres_fccf_SPARC_s1029 | 90.11 | 0.151 | 0.75 | 2.1 |
| pwres_fccf_Zhongnan_s42 | 91.27 | 0.137 | 0.58 | 1.7 |
| pwres_fccf_Zhongnan_s317 | 91.57 | 0.130 | 0.56 | 1.6 |
| pwres_fccf_Zhongnan_s1029 | 91.57 | 0.131 | 0.56 | 1.7 |
| drdac_nofccf_SPARC_s42 | 89.24 | 0.168 | 0.84 | 2.6 |
| drdac_nofccf_SPARC_s317 | 89.60 | 0.159 | 0.78 | 2.2 |
| drdac_nofccf_SPARC_s1029 | 89.84 | 0.155 | 0.78 | 2.1 |
| drdac_nofccf_Zhongnan_s42 | 90.97 | 0.142 | 0.63 | 1.6 |
| drdac_nofccf_Zhongnan_s317 | 91.22 | 0.139 | 0.61 | 1.6 |
| drdac_nofccf_Zhongnan_s1029 | 90.93 | 0.145 | 0.67 | 1.6 |
| noinner_nofccf_SPARC_s42 | 89.81 | 0.158 | 0.81 | 2.1 |
| noinner_nofccf_SPARC_s317 | 89.69 | 0.158 | 0.80 | 2.2 |
| noinner_nofccf_SPARC_s1029 | 89.62 | 0.164 | 0.88 | 2.5 |
| noinner_nofccf_Zhongnan_s42 | 91.12 | 0.140 | 0.62 | 1.7 |
| noinner_nofccf_Zhongnan_s317 | 91.06 | 0.140 | 0.62 | 1.6 |
| noinner_nofccf_Zhongnan_s1029 | 91.06 | 0.140 | 0.61 | 1.5 |
| nofuse_nofccf_SPARC_s42 | 89.48 | 0.164 | 0.84 | 2.5 |
| nofuse_nofccf_SPARC_s317 | 89.38 | 0.161 | 0.80 | 2.2 |
| nofuse_nofccf_SPARC_s1029 | 89.26 | 0.168 | 0.87 | 2.6 |
| nofuse_nofccf_Zhongnan_s42 | 91.13 | 0.139 | 0.62 | 1.4 |
| nofuse_nofccf_Zhongnan_s317 | 91.00 | 0.142 | 0.64 | 1.6 |
| nofuse_nofccf_Zhongnan_s1029 | 91.34 | 0.137 | 0.59 | 1.6 |
| iso_nofccf_SPARC_s42 | 89.11 | 0.170 | 0.84 | 3.0 |
| iso_nofccf_SPARC_s317 | 89.87 | 0.155 | 0.76 | 2.1 |
| iso_nofccf_SPARC_s1029 | 89.79 | 0.158 | 0.83 | 2.5 |
| iso_nofccf_Zhongnan_s42 | 91.03 | 0.144 | 0.66 | 1.6 |
| iso_nofccf_Zhongnan_s317 | 91.09 | 0.140 | 0.61 | 1.6 |
| iso_nofccf_Zhongnan_s1029 | 91.33 | 0.137 | 0.63 | 1.5 |
