# 3090 消融实验统一运行说明

## 目标
在 3090 上重跑论文最终消融所需的两张表，全部结果以 3090 本次运行为准（不要混用 3060 或旧的 `exp/fccf-2026-12` 结果）：

1. **表 1：总体模块消融**（FCCF × DMADR 的 2×2 组合 + 参数匹配对照）；
2. **表 2：DMADR 内部结构消融**（在**不带 FCCF** 的 U-Net 上做，避免 FCCF 掩盖结构差异）。

每个配置均需要：
- 两个数据集：`SPARC`、`Zhongnan`
- 3 个随机种子：`42`、`317`、`1029`
- 共 `9 个配置 × 2 数据集 × 3 seed = 54 次训练`，串行运行；按 3090 约 1 小时/配置（2 数据集 × 3 seed）估算，总计约 9 小时。

---

## 1. 代码版本（必须先检查）

使用 `main` 分支提交 **`68cb768`**（或包含该提交的更新版本）中的：

- `networks/unet.py`
- `train.py`

该版本已包含 `--enc_conv` 的下列选项：

`std`, `pwres`, `drdac`, `dmadr`, `dmadr_noinner`, `dmadr_nofuse`, `dmadr_iso`

如果 3090 当前工作区在 `exp/fccf-2026-12` 或其他旧分支：

1. 不要直接依赖旧分支里的移植版本；
2. 建议新建分支或从 `main` 同步上述两个文件（或直接使用 `origin/main` 最新代码，但必须确认包含 `68cb768` 的消融变体）；
3. 运行前检查：

```bash
python train.py --help | grep -E "dmadr_noinner|dmadr_nofuse|dmadr_iso|drdac|pwres"
```

若输出中没有这些选项，先同步代码，不要开始跑。

---

## 2. 统一训练配置

所有配置都使用同一套命令参数，**唯一变化的是 `--enc_conv` 和是否传 FCCF 参数**：

```bash
python train.py \
  --dataset Carotid \
  --list_dir ./lists/lists_official \
  --recipe a0 \
  --batch_size 16 \
  --grad_accum 1 \
  --max_epochs 100 \
  --eval_test_every 0 \
  --arch unet \
  --unet_style plain \
  --unet_base 32 \
  --enc_conv <VARIANT> \
  --subset <SPARC|Zhongnan> \
  --seed <42|317|1029> \
  --tag <TAG>
```

### FCCF 开关

**带 FCCF** 时额外追加：

```bash
--fgr 1 --fgr_pos dec --fgr_mode whole --fgr_cross 1 --fgr_band split
```

**不带 FCCF** 时：上述 `--fgr*` 参数全部不传（默认 `--fgr 0`）。

> 本批实验统一使用与现有 3090 U-Net 对比相同的 A0 配方（100 epoch、bs16），暂不叠加二阶段训练协议；若最终决定加协议，必须把表中所有行都用同一协议重跑，不能混口径。

---

## 3. 实验矩阵

### 表 1：总体模块消融（FCCF × DMADR）

| 编号 | 变体 | enc_conv | FCCF | 建议 snapshot tag |
|---|---|---|---|---|
| A1 | 标准 U-Net（基线） | `std` | 否 | `ab3090_unet32_nofccf` |
| A2 | U-Net + FCCF | `std` | 是 | `ab3090_unet32_fccf` |
| A3 | U-Net + DMADR | `dmadr` | 否 | `ab3090_unet32_dmadr_nofccf` |
| A4 | **U-Net + DMADR + FCCF（完整方法）** | `dmadr` | 是 | `ab3090_unet32_dmadr_fccf` |
| A5 | U-Net + pwres + FCCF（参数匹配对照） | `pwres` | 是 | `ab3090_unet32_pwres_fccf` |

### 表 2：DMADR 内部结构消融（**全部不带 FCCF**）

| 编号 | 变体 | enc_conv | FCCF | 建议 snapshot tag |
|---|---|---|---|---|
| B0 | 标准 U-Net（基线，复用 A1） | `std` | 否 | `ab3090_unet32_nofccf` |
| B1 | DRDAC（原始单 rate=3 各向同性双残差） | `drdac` | 否 | `ab3090_unet32_drdac_nofccf` |
| B2 | DMADR 去内残差 | `dmadr_noinner` | 否 | `ab3090_unet32_noinner_nofccf` |
| B3 | DMADR 去外层 concat+1×1 融合 | `dmadr_nofuse` | 否 | `ab3090_unet32_nofuse_nofccf` |
| B4 | DMADR 方向支路换各向同性三支路 | `dmadr_iso` | 否 | `ab3090_unet32_iso_nofccf` |
| B5 | DMADR 完整（复用 A3） | `dmadr` | 否 | `ab3090_unet32_dmadr_nofccf` |

> 表 2 不需要另跑 B0/B5，只复用 A1/A3 的同一次运行结果即可。

---

## 4. 运行优先级与调度顺序

如果时间有限，严格按下面顺序执行，保证关键结果先出来：

1. **A4 `dmadr + FCCF`**（最终方法主结果，最高优先级）
2. **A1 `std` 无 FCCF**
3. **A2 `std + FCCF`**
4. **A3 `dmadr` 无 FCCF**
5. **A5 `pwres + FCCF`**
6. **B1 `drdac` 无 FCCF**
7. **B2 `dmadr_noinner` 无 FCCF**
8. **B3 `dmadr_nofuse` 无 FCCF**
9. **B4 `dmadr_iso` 无 FCCF**

每个配置内部依次跑：
`SPARC s42 → SPARC s317 → SPARC s1029 → Zhongnan s42 → Zhongnan s317 → Zhongnan s1029`

要求：
- 串行执行，不要并发多个训练抢 GPU；
- 每个配置/种子的日志单独保存，例如：
  `logs/queue/ab3090_<variant>_<subset>_s<seed>.log`
- 用独立 tag（见上表），不要覆盖已有快照；
- 如果某个 job 失败，记录失败原因并继续跑剩余 job，但必须在汇总中标为 `FAILED`，不要静默跳过。

---

## 5. 结果汇总要求

全部跑完后，在仓库生成汇总文件（建议 `docs/results_3090_ablation.md`），并为两张表给出 **3-seed 均值 ± 标准差**，指标包括：
`Dice (%)`、`ASSD`、`HD`、`|ΔArea| (mm²)`。

每张表至少包含以下结构：

### 表 1
| 方法 | 数据集 | DSC | ASSD | HD | \|ΔArea\| |
|---|---|---|---|---|---|
| U-Net baseline | SPARC | ... | ... | ... | ... |
| U-Net + FCCF | SPARC | ... | ... | ... | ... |
| U-Net + DMADR | SPARC | ... | ... | ... | ... |
| U-Net + DMADR + FCCF | SPARC | ... | ... | ... | ... |
| U-Net + pwres + FCCF | SPARC | ... | ... | ... | ... |
| （Zhongnan 同上） | | | | | |

### 表 2
| 方法（无 FCCF） | 数据集 | DSC | ASSD | HD | \|ΔArea\| |
|---|---|---|---|---|---|
| U-Net baseline | SPARC | ... | ... | ... | ... |
| DMADR | SPARC | ... | ... | ... | ... |
| DRDAC | SPARC | ... | ... | ... | ... |
| noinner | SPARC | ... | ... | ... | ... |
| nofuse | SPARC | ... | ... | ... | ... |
| iso | SPARC | ... | ... | ... | ... |
| （Zhongnan 同上） | | | | | |

同时保存逐 seed 原始指标到 CSV，便于核查，例如：
`logs/queue/ab3090_summary.csv`，列：
`key,variant,tag,subset,seed,dice,assd,hd,dA_abs,status,log_path`

---

## 6. 结果合理性自检（仅作 sanity check，不可直接抄写）

3060 本地同一配置的参考值（3090 数值可以略有差异，但方向应一致）：

| 配置 | SPARC DSC | Zhongnan DSC |
|---|---|---|
| std 无 FCCF | 88.30±0.22 | 90.31±0.17 |
| std + FCCF | 90.01±0.10 | 91.42±0.10 |
| dmadr 无 FCCF | 89.54±0.08 | 91.10±0.10 |
| dmadr + FCCF | 90.35±0.13 | 91.69±0.12 |
| pwres + FCCF | 89.93±0.45 | 91.42±0.12 |

若 3090 结果与上表方向明显矛盾（例如 `std` 无 FCCF 反而高于 `std+FCCF` 很多，或 `dmadr+FCCF` 大幅低于 `std+FCCF`），先检查：
- 是否用错 `--enc_conv`/是否漏传或多传 `--fgr` 参数；
- 数据集/lists 是否一致；
- 是否用了旧代码版本或旧快照。

---

## 7. 交付物清单

1. 两张消融表的 3-seed 均值±标准差（Markdown）；
2. 逐 seed 原始指标 CSV；
3. 所有训练日志路径；
4. 异常/失败 job 列表（若有）。
