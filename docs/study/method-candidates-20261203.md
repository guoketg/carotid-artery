# 距离/边界方法候选与夜间规划（2026-12-03）

目的：在不重复已试方法的前提下，筛选能同时改善 Dice 与 HD 的训练期方法，作为论文主方法或主方法的组成部分。

## 0. 约束

- 主方法必须是训练期损失/监督，测试期后处理只作诊断
- 单变量：叠在 FGR-Cross split 上，R50/SPARC 先筛，过门槛再扩 U-Net 与 Zhongnan
- 统一 a0 协议：seed 42、100 epoch、bs8/ga1、224 输入、HD 单位 mm
- 多 seed 暂缓，等候选方法收敛后再补

## 1. 已试清单（排除）

| 类别 | 已试内容 | 结论 |
| --- | --- | --- |
| HD 尾部 | RHD mean/tail/topk、CVaR、rhdcvar、有界 top-k | 均未过 −0.1 |
| 边界距离 | Kervadec 边界损失、DDBE、ABL、SurfaceDice | 未过门槛 |
| 拓扑 | CAHL 连通域/孤立岛 | 未过门槛 |
| 距离场 | SDF aux / SDF out | ZN 为负，SPARC 崩溃 |
| 最优传输 | 平衡 Sinkhorn（sym/fp/fn/max、clamp/soft、k）、UOT、半松弛、Bures、Max-sliced | 仅 Bures 四格 HD 同向，最大 −0.09 |
| 其他距离 | MMD、Active contour 周长 | −0.01～−0.04 |
| 训练设置 | SGD、尺度抖动、Focal | 均未过门槛 |
| 后处理 | 最大连通域、填洞 | 测试期，仅作诊断 |
| 结构 | FGR / FGR-Cross / TransUNet / UNet++ / DeepLabv3+ | FGR-Cross split 为当前基线 |

## 2. 候选方法（按优先级）

### T1-1 Boundary IoU 损失

- 论文：Cheng et al., *Boundary IoU*, CVPR 2021
- 机制：只在 GT 边界带宽 d 内计算 IoU，`L=1−BIoU`，把监督集中到边界带
- 对 HD：边界带内误差直接对应边界偏移；但远离 GT 的孤立岛不在带内，需与连通域项配合
- 成本：低，复用现有边界图
- 风险：可能忽略远处假阳岛，HD 反而不稳

### T1-2 Level-set 曲率 + 区域拟合损失

- 论文：HDNeXt, ACCV 2024（曲率项 + 区域拟合）；Bimodal Carotid US Segmentation（颈动脉曲率代价项）
- 机制：`L = λ1·∫|∇H(φ)|·curvature + λ2·region fitting`，在边界上罚高曲率与区域不一致
- 对 HD：抑制锯齿和孤立小岛，直接平滑边界几何
- 成本：中，Sobel/Laplacian 即可近似
- 风险：过度平滑会掉 Dice，需小权重

### T1-3 星凸 / 极坐标径向损失

- 论文：Star-convex polygon instance segmentation（2024）；GAPNet 指出颈动脉应加 star-convexity 先验；Vessel wall polar conversion（IEEE）
- 机制：以质心为中心取 72 个角度，沿射线求预测边界半径 r(θ)，与 GT 半径做 L1；星凸约束天然只允许单闭合轮廓
- 对 HD：直接消除孤立岛和多轮廓，半径误差与 HD 同量纲
- 成本：中高，需要可微射线采样（soft-argmax）
- 风险：GT 若非严格星凸会有偏差，需先统计

### T2-1 Betti matching / 持续同调拓扑损失

- 论文：Stucki et al., *Topologically Faithful Multi-class Segmentation*, 2024；SATLoss, 2024
- 机制：对预测与 GT 的持续条码做匹配，罚未匹配的连通分量/孔洞
- 对 HD：直接针对假阳岛和孔洞，比 CAHL 更严格
- 成本：高，需要 cubical complex 或快速近似
- 风险：实现重，单臂调试时间长

### T2-2 管壁厚度平滑先验

- 来源：自研（颈动脉域知识），暂无直接同名论文
- 机制：沿法向估计管壁厚度 t(θ)，罚 `Var(t)` 与相邻角度差分；厚度突变通常对应 HD 大误差
- 对 HD：约束内外边界平行，减少局部鼓包
- 成本：中，需要内外边界配对
- 风险：单掩膜数据下厚度定义需明确

### T2-3 边界法向一致性损失

- 论文：mesh/重建中的 normal consistency loss（非分割专用）
- 机制：Sobel 求两侧边界法向，`1−cos(n_pred, n_gt)` 在匹配点上平均
- 对 HD：修正切向错位和锯齿，成本最低
- 风险：增益可能落在噪声带

### T3 其他

- Lovász-Softmax（CVPR 2018）：IoU 替代损失，主要涨 Dice，HD 间接
- 对抗边界判别器：不稳定，不优先
- 自蒸馏/一致性正则：训练技巧，论文故事弱

## 3. 建议顺序与夜间排期

当前核心 8 臂（BURES 消融 + 公平经典基线）预计 02:00 收口，之后接：

| 时间 | 臂 | 时长 |
| --- | --- | --- |
| 02:00 | BOUNDARY-IOU / R50-SPARC | 18 min |
| 02:20 | CURV-LEVELSET / R50-SPARC | 20 min |
| 02:40 | STAR-POLAR / R50-SPARC | 25 min |
| 03:05 | NORMAL-CONSIST / R50-SPARC | 18 min |
| 03:25 | THICKNESS / R50-SPARC | 25 min |
| 03:50 | BETTI（若实现完成） | 40 min |
| 04:30 后 | 过门槛的方法扩 U-Net/ZN | 按需 |

先做 T1-1、T1-2、T1-3 三条；若都不过 −0.1，再投入 Betti 与厚度先验。

## 3.1 已实现与排队（2026-12-03 夜）

四项已实现为可叠加项，权重默认 0，可任意组合：

| 参数 | 方法 | 权重 | 1 epoch 冒烟 val |
| --- | --- | --- | --- |
| `--biou_w` | Boundary IoU（band=3） | 0.2 | 83.01 |
| `--curv_w` | level-set 曲率正则 | 0.0005 | 82.67 |
| `--sp_w` | 星凸/极坐标径向 | 0.2 | 82.73 |
| `--norm_w` | 边界法向一致性 | 0.2 | 80.12 |

权重按初始梯度量级校准到主损失的 10–20%；曲率项梯度天然大，权重取 5e-4。法向项在真实数据上会拖低 1 epoch 指标，保留作负结果对照。

队列（[geo_20261203.csv](file:///E:/mkl/code/python_code/carotid-artery/scripts/manifests/geo_20261203.csv)，接在核心 8 臂之后）：

1. BIOU / CURV / SP / NORM 单开
2. BIOU+CURV
3. SP+BIOU
4. SP+CURV
5. SP+BIOU+CURV

全部先跑 R50/SPARC，约 04:30 收口。尚未实现：Betti matching（需 cubical complex）、管壁厚度先验（需明确单掩膜下的厚度定义），等待论文细节。

## 3.2 已下载原文的要点（2026-12-03）

`pdf/SINGLE-SHOT STAR-CONVEX.pdf`（Star-convex polygon，2025）：

- 结构是逐像素预测 K 个径向距离 + 边界距离概率，再 NMS 组装多边形；不是把径向项当加性损失
- K=32，λ1=0.2，λ2=1e-4，λ3=1，ε=1e-7
- 损失 = 边界距离概率 BCE + 径向距离 L1 + 星心正则
- 对本地 `--sp_w` 的启示：当前实现是加性近似，若要严格复现需改成径向头

`pdf/Topologically Faithful Multi-class Segmentation.pdf`（Betti matching，2024）：

- 多类扩展：逐类投影到单类，再做持续条码匹配
- 损失拆成 matched / unmatched 两部分，新增权重 γm、γu
- 官方代码：github.com/AlexanderHBerger/multiclass-BettiMatching
- 精确超参在补充材料，正文未给全

## 4. 判定

- 有效：HD 相对同格 split 下降 ≥0.1，且 Dice 不低于 −0.3
- 边缘：HD 下降 0.05–0.1，Dice 不降，可进 2×2 复核
- 无效：HD 下降 <0.05 或 Dice 明显下降

## 5. 非 OT 的点集到点集距离（2026-12-04）

导师要求不能只停在 OT。OT 族（Sinkhorn / UOT / 半松弛 / Bures / max-sliced）的共同点是
**带边缘约束的质量搬运**；下面两条只做最近邻/软指派，不做质量守恒，属于另一类集合距离。

### 5.1 Chamfer Distance（CD）

设预测边界点集 `P={p_i}`（质量 `a_i`）、GT 边界点集 `G={g_j}`（质量 `b_j`），
`C_ij=||p_i-g_j||`，则

```
d(P→G) = Σ_i a_i · min_j C_ij      # 预测点离 GT 多远（压假阳岛）
d(G→P) = Σ_j b_j · min_i C_ij      # GT 点离预测多远（压漏检）
L_CD   = d(P→G) + d(G→P)           # 经典 CD；--chamfer_mode max 时取两者最大值
```

- 文献：Fan et al., *A Point Set Generation Network for 3D Object Reconstruction*, CVPR 2017；
  Achlioptas et al., *Learning Representations and Generative Models for 3D Point Clouds*, ICML 2018。
- 与 OT 的区别：每个点独立找最近邻，没有传输矩阵、没有边缘约束、没有 Sinkhorn 迭代。
- 实现：复用 `_boundary_points` 的 top-k 边界采样（k=256，`spacing_yx=0.665`），
  权重经边界响应回传；`--loss chamfer --chamfer_w 3.0 --chamfer_mode sum`。
- 风险：最近邻是 many-to-one，可能把多个预测点吸到同一 GT 点；靠 Dice/CE 主项维持区域覆盖。

### 5.2 Coherent Point Drift（CPD）

把 GT 边界点看作以预测边界点为高斯中心的 GMM 采样，最小化负对数似然：

```
p(x_n) = (1-w)·Σ_m a_m N(x_n | p_m, σ²I) + w·U
L_CPD  = −Σ_n b_n log p(x_n) / Σ_n b_n      # 双向各算一次取平均
```

- 文献：Myronenko & Song, *Point Set Registration: Coherent Point Drift*, TPAMI 2010。
- 与 OT 的区别：后验责任是软最近邻，不做质量搬运/边缘约束；σ 起平滑作用。
- 实现：`--loss cpd --cpd_w 0.2 --cpd_sigma 0.05 --cpd_outlier 0.1 --cpd_mode sym`；
  损失减去完全重合时的参考密度，只在 0 附近起算（常数平移，不改梯度）。
- 风险：σ 太小退化成硬最近邻，σ 太大对远点不敏感；0.05 归一化坐标约 13 像素。

### 5.3 CPU 冒烟与权重标定

`scripts/smoke_setset.py`（CPU，不占 GPU）结果：

| 方法 | 位移 4px 损失 | 位移 20px 损失 | 梯度 | 空 GT | 10% 梯度份额建议权重 |
| --- | --- | --- | --- | --- | --- |
| Chamfer-sum | 0.0101 | 0.0567 | 有限非零 | 0 | 4.8 |
| CPD-sym | 1.629 | 1.889 | 有限非零 | 0 | 0.22 |

两条都满足：位移越大损失越大、梯度有限非零、空 GT 为 0。
实际队列取 Chamfer w=3.0、CPD w=0.2（略保守，避免早期压坏 Dice）。

### 5.4 队列

先 1 epoch GPU 冒烟验证接线，再跑 100 epoch 全量；均叠在 FGR-Cross split、R50、SPARC、a0、seed 42：

| 臂 | 配置 | 状态 |
| --- | --- | --- |
| CHAMFER-R50-SPARC | `--loss chamfer --chamfer_w 3.0 --chamfer_mode sum` | 冒烟后自动排队 |
| CPD-R50-SPARC | `--loss cpd --cpd_w 0.2 --cpd_sigma 0.05 --cpd_outlier 0.1` | 冒烟后自动排队 |

清单：[setset_nonot_20261204.csv](file:///E:/mkl/code/python_code/carotid-artery/scripts/manifests/setset_nonot_20261204.csv)。
判定仍按同格 split：HD ≤ −0.1 且 Dice 不低于 −0.3 才算有效。
