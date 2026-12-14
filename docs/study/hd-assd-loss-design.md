# HD/ASSD 距离损失设计草案

> 2026-12-02。导师要求：论文主方法必须是**直接提升距离指标（HD/ASSD）的损失函数**。
> 现有距离损失（RHD #82 的 mean/tail/topk、CVaR、rhdcvar、边界带 CE、ABL）在 R50 上均已封口。
> 本文记录三条“换误差几何”的新损失、诊断口径与实验矩阵；未跑出的数字不写。

## 0. 为什么之前说“损失轴封口”，现在又有思路

之前封口的是**同一族**损失：都在 224 网格上用**各向同性像素距离**做逐像素加权或距离剖面聚合，区别只是权重、聚合阶数、top-k、腐蚀半径。换这些参数不换误差几何，所以在 ±0.3 噪声带内反复失败。

新思路换的是**误差几何**，不是权重：

| 旧族（已封口） | 新族（本草案） |
|---|---|
| 像素距离加权、距离剖面 mean/tail/topk | 物理间距对齐：按 mm 而非 px 计算距离 |
| 单侧/双侧距离的加权平均 | 边界点集最优传输：全局匹配而不是逐像素 |
| 逐像素惩罚 | 连通域/拓扑：罚“孤立岛”而不是罚“距离值” |

所以不是“损失轴突然打开”，而是**同族穷尽、跨族还没试**。

## 1. 候选 A：物理间距对齐的距离损失（AADL）

### 问题

HD/ASSD 在原始网格上按 **mm** 计算；训练在 224 网格上按 **px** 计算，且 x/y 两轴等权。若原始 NIfTI 的 `sx != sy`，224 网格上的纵向 1 px 与横向 1 px 在评价里代价不同，损失却当成一样重——优化目标与评价指标错位。

### 做法

对每个样本，原始 spacing `(zy, zx)` mm/px，原图 `(H, W)`，224 网格上的等效间距：

```text
sy_eff = zy * H / 224
sx_eff = zx * W / 224
```

把 RHD top-k 里的 EDT 改成 `distance_transform_edt(mask, sampling=(sy_eff, sx_eff))`，距离、`scale`、top-k 全部用 mm。其余逻辑不变，形成与现有 `--rhd_profile topk` 的单变量对照。

### 新颖性

现有 HD 损失（RHD、CVaR、ABL）都用像素距离；没有把评价用的物理间距写进损失。对超声这种各向异性数据，这是“指标对齐”层面的新损失，而不是新的加权函数。

### 风险

- 若 `sx/sy ≈ 1`，AADL 退化为 RHD，无意义；必须先诊断。
- 增强里的旋转会让间距轴旋转，第一版忽略旋转，作为近似。

## 2. 候选 B：边界点集最优传输损失（OTBL）

### 做法

预测边界与 GT 边界各取点集/分布 `P_pred`、`P_gt`，用 Sinkhorn 求传输计划 `T`：

```text
L_assd = <T, C>,   C_ij = ||p_i - q_j||
L_hd   = TopKMax(C over T) 或 max-sliced Wasserstein
L_dist = λ_assd * L_assd + λ_hd * L_hd
```

### 新颖性

RHD 是“距离剖面加权”，OT 是“全局点集匹配”；能同时处理漏检与错检，不依赖固定腐蚀半径。颈动脉斑块分割里没有现成 OT 边界损失。

### 风险

Sinkhorn 温度、迭代数、边界点采样都要调；比 AADL 复杂，但 3060 可跑。

## 3. 候选 C：连通域/拓扑感知损失（CAHL）

### 观察

HD 是 max 指标，一个远离主体的孤立假阳岛就能把 HD 拉爆。现有损失都在罚“距离值”，没有罚“连通性”。

### 做法

对阈值化预测取最大连通域（detach），算其余前景像素到它的距离，惩罚远离主体的孤立像素：

```text
L_conn = Σ p_i * max(0, d_main(i) - τ)
```

与 RHD top-k 组合，直接针对 far-FP。

### 新颖性

拓扑/连通性约束与现有距离损失正交，是 HD 尾部误差的直接来源。

### 风险

最大连通域是硬选择，梯度只走 `p_i`；τ 需要标定，避免压掉合法小斑块。

## 4. 先做两个诊断（不训练）

1. **物理间距各向异性**：读官方列表里全部 NIfTI 头，统计 `sy_eff/sx_eff` 的中位数、IQR、>1.2 的比例。
   - 中位比 >1.2 且多数病例同向 → AADL 优先。
   - 接近 1 → AADL 跳过。
   - **诊断结果（2026-12-02，n=510/636）**：原始像素为正方形（SPARC 0.065 mm、ZN 0.067 mm），但 resize 到 224 后 `sy_eff/sx_eff` 中位 **0.665**，p5–p95 均 0.661–0.667。224 网格纵向 1 px 只代表横向 0.665 倍的物理距离，AADL 成立。
2. **HD 误差分解**：对当前 split 模型的测试预测，逐例算 miss 与 far-FP 对 HD 的贡献。
   - far-FP 孤立岛主导 → CAHL 优先。
   - 边界整体偏移主导 → OTBL 优先。
   - 误差沿某一轴集中 → AADL 优先。

## 5. 实验矩阵（一律叠在 FGR-Cross split）

宿主：`--arch baseline --vit_layers 0 --fgr 1 --fgr_pos dec --fgr_mode whole --fgr_cross 1 --fgr_band split`，`--recipe a0`，seed 42。

| 臂 | 损失 | 对照 |
|---|---|---|
| split baseline | 无新增距离项 | 已有读数：SPARC 90.729 / 0.143 / 0.721；ZN 92.346 / 0.120 / 0.523 |
| AADL | `--loss rhd --rhd_profile topk --rhd_spacing 1` | split 同格 |
| OTBL | `--loss otbl` | split 同格 |
| CAHL | `--loss cahl` | split 同格 |

判定（对 split 同格）：`ΔDice ≥ -0.3`、`ΔHD ≤ -0.1 mm`、`ASSD` 下降；单 seed 筛选，过线再补 317/1029。

**实现与状态（2026-12-02）**：

- `utils._edt_to_foreground` / `_rhd_topk` / `regional_hd_loss` 增加 `spacing_yx`；`train.py` 增加 `--rhd_spacing_yx`（仅 topk），`trainer.py` 传入。
- 冒烟 `scripts/smoke_rhd_spacing.py` **5/5 PASS**：纵向误差 0.225→0.1496、横向不变、梯度有限非零、空 GT=0。
- 队列 `scripts/manifests/aadl_split_20261202.csv` 四臂 = {SPARC,ZN}×{pixel 1.0, aniso 0.665}，18:57:15 起跑；SPARC 两臂完成，ZN 两臂在 31/100 按用户决定停止。
- **结果（SPARC，n=160）**：像素对照 90.808 / 0.1407 / 0.6860；AADL 90.758 / 0.1415 / 0.6752。AADL 对像素对照 ΔDice −0.05、ΔASSD +0.0008、ΔHD −0.011，**无有效增益，AADL 轴封口**。详见 `docs/results.md` §21。
- **下一步**：CAHL（连通域/孤立岛）或 OTBL（边界点集 OT）；不再在 RHD 上叠间距变体。

## 6. 参考

- RHD #82：Guzzi et al., Regional Hausdorff Loss, MLMI 2025（本仓库 `utils.regional_hd_loss`）。
- CVaR / rhdcvar：本仓库 `trainer.py` 的 `cvartail_seg_loss_parts` / `rhdcvar_seg_loss_parts`。
- ABL：AAAI 2022 Active Boundary Loss（本仓库 `networks/abl.py`）。
- Sinkhorn / 最优传输：Cuturi, Sinkhorn Distances, NeurIPS 2013。
- 拓扑/连通性损失：persistent homology / topological loss 方向，待补具体 2025 文献。
