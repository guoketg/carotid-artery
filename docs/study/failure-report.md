# 失败实验与失败文献汇总（导师汇报用）

> 2026-12-02。目的：把“已经试过、但没有过门槛”的本地实验和公开论文方法集中列出，便于导师判断哪些轴已经封口、哪些还值得投入。
> 判定口径：单 seed 筛选；过线 = ΔDice ≥ +0.5 且 ΔHD ≤ −0.1（对同数据集 A0 基线）；损失叠加另看“对 split”的归因增量。
> 数字来源：`docs/results.md` §1–§21；文献出处见 `docs/study/tried-methods-references.md`。

## 1. 本地失败实验（按轴）

### 1.1 结构 / 融合 / 注意力轴

| 方法 | 宿主 | 数据集 | 结果（Dice / ASSD / HD 或 Δ） | 判定 |
|---|---|---|---|---|
| BDFR-Net DDBE×4（ACAM 关，Haar） | R50 | SPARC | 90.925 / 0.136 / 0.629；ΔDice +0.435，ΔHD −0.077 | 单库最好结构臂，但未过 +0.5；未跑 ZN |
| BDFR-Net 完整版（DDBE + ACAM） | R50 | SPARC | 90.65 / 0.142 / 0.61 左右；ΔDice +0.14 | 未过门槛 |
| FreqFusion（ALPF+offset+AHPF） | R50 | SPARC | 90.573；ΔDice +0.083 | 噪声带 |
| FDFUNet FEM | R50 | SPARC | ΔDice −0.098 | 负 |
| WRMM（WMREN 编码器/并联） | R50 | SPARC | 89.739 vs r50 直连 89.631；低于 A0 | 不迁移 |
| FreqDINO FGBR（四级全挂） | R50 | SPARC / ZN | −0.09 / +0.001；+0.09 / −0.011 | 两库均失败 |
| CBAM（解码器四级输出端） | R50 | SPARC / ZN | +0.01 / +0.015；+0.16 / −0.023 | 失败 |
| SE / 通道注意力 | R50 | SPARC | ≈0 | 失败 |
| ABF（非对称频带搬运） | R50 | SPARC | +0.037 | 噪声带 |
| 双骨干·四级跨支注意力 | TransUNet | SPARC | 90.32 / 0.1465 / 0.67 vs 单骨干 90.32 / 0.1457 / 0.64 | 无增益 |
| 双骨干·门控 / 可变形大核 / MS-CAM | TransUNet | SPARC | 90.24–90.60；HD 0.61–0.67 | 单 seed 方向，未复现 |
| ViT-only（纯 ViT-B/16） | ViT | SPARC | 89.19 / 0.212 / 0.78 vs TransUNet 90.32 | ViT 零贡献，封存 |
| XNet（ICCV 2023，从头训） | 双支 | SPARC | 87.06 vs U-Net 86.55，+0.51 | 小于 1.0 门槛；非预训练对照 |
| GobletNet（TMI 2025，从头训） | 双支 | SPARC | 86.28（λ0.3）/ 87.15（λ0） vs U-Net 86.55 | 原配置负；λ0 仅追平，无净增益 |

### 1.2 边界 / 距离损失轴（叠在 split 上）

| 损失 | 宿主 | 对 split 的 ΔDice / ΔHD（SPARC） | 对 split 的 ΔDice / ΔHD（ZN） | 判定 |
|---|---|---|---|---|
| RHD（sym, I6, w0.5） | R50 | +0.01 / −0.064 | −0.18 / −0.019 | HD 单向小幅改善，Dice 不改善；未过门槛 |
| RHD（sym, I6, w0.5） | U-Net | **−0.80 / +0.11** | +0.36 / −0.04 | 符号随宿主翻转，不可迁移 |
| 边界带加权 CE | R50 | −0.23 / −0.011 | −0.40 / +0.016 | 失败 |
| RHD + 边界带 CE | R50 | −0.24 / −0.030 | −0.23 / −0.005 | 失败 |
| ABL（8 方向主动边界） | R50 | −0.31 / +0.015 | −0.09 / −0.017 | 失败 |
| 斑点扰动一致性 | U-Net | −0.73 / 未单独列 | +0.31 / −0.03 | 未复现，双前向成本高 |
| CVaR / rhdcvar | R50 | 未过门槛（见 §10/§14） | — | 失败 |
| AADL（间距感知 RHD topk） | R50 | 对像素对照 ΔDice −0.05 / ΔASSD +0.0008 / ΔHD −0.011 | 未跑 | 失败，间距几何封口 |

### 1.3 训练 / 属性 / 边缘监督轴

| 方法 | 宿主 | 数据集 | 结果 | 判定 |
|---|---|---|---|---|
| attr_a0_ctrl | U-Net | SPARC | 89.39 / 0.167 / 0.88 vs 基线 88.831 / 0.175 / 0.849 | Dice +0.56，HD +0.031，失败 |
| attr_cedice | U-Net | SPARC | 89.05 / 0.174 / 0.92 | Dice +0.22，HD +0.071，失败 |
| attr_prep | U-Net | SPARC | 88.99 / 0.175 / 0.96 | Dice +0.16，HD +0.111，失败 |
| attr_edgebase1 | U-Net | SPARC | 88.53 / 0.182 / 0.94 | Dice −0.30，HD +0.091，失败 |

## 2. 失败文献（在本项目/本数据上未复现或未迁移成功）

| 论文 | 出处 / 年份 | 我们试了什么 | 本地结果 | 失败原因 / 限制 |
|---|---|---|---|---|
| BDFR-Net | MICCAI 2026 | DDBE 三支频率解耦、ACAM | R50 SPARC +0.435 / −0.077 | 未过 +0.5；只在 SPARC 单库；强预训练骨干上增益被容量优势淹没 |
| FreqFusion | NeurIPS 2024 | ALPF + offset + AHPF | R50 SPARC +0.083 | 噪声带；融合点不适配 DecoderCup 尾级 |
| FDFUNet | Neural Networks 2024 | 多尺度频域滤波 FEM | R50 SPARC −0.098 | 负；预训练 R50 上无可迁移增益 |
| WMREN | IJCAI 2025 | WRMM / MLKM / WRDM | R50 SPARC 89.739 vs r50 直连 89.631 | 低于 A0；频域假设与颈动脉超声不匹配 |
| FreqDINO | arXiv 2512.11335（2025） | FGBR 边界原型 K/V | R50 两库 −0.09 / +0.09 | 边界原型没有翻正跨支 QKV 的负结果 |
| CBAM | ECCV 2018 | 通道 + 空间注意力 | R50 两库 +0.01 / +0.16 | 强基线上无边界感、无增益 |
| SE | CVPR 2018 | 通道重标定 | R50 SPARC ≈0 | 同上 |
| ABL | AAAI 2022 | 8 方向主动边界损失 | R50 split 上两库 −0.31 / −0.09 | 只动边界像素，未改变距离结构 |
| RHD | MLMI 2025 | 对称区域 Hausdorff 损失 | R50 split 上 HD −0.064 / −0.019，Dice +0.01 / −0.18；U-Net SPARC −0.80 / +0.11 | 效应小且随宿主翻转；未过 −0.1 |
| Boundary Loss | MIDL 2019 / MedIA 2021 | 边界距离加权 CE | R50 split 上 −0.23 / −0.40 | 失败 |
| CVaR | Rockafellar & Uryasev 2000（本项目自研组合） | 尾部距离风险 | R50 未过门槛 | 与 RHD 同族，权重/聚合改不动误差几何 |
| XNet | ICCV 2023 | 双支 X 形交叉融合 | 从头训 87.06 vs U-Net 86.55，+0.51 | 小于 1.0 门槛；非预训练对照 |
| GobletNet | IEEE TMI 2025 | 双支 CNN + FAM | 从头训 86.28 / 87.15 vs U-Net 86.55 | 原配置负；λ0 仅追平；设计假设来自电镜，不匹配超声斑点 |

## 3. 结论（给导师的一句话）

- **结构/融合/注意力轴**：BDFR、FreqFusion、FDFUNet、WMREN、FreqDINO、CBAM、SE、双骨干、ViT-only、XNet、GobletNet 都没有在 R50 或 U-Net 上给出可复现的双门槛增益；该轴基本封口。
- **边界/距离损失轴**：RHD、Boundary、CVaR、ABL、斑点一致性、AADL 全部试过；RHD 只在 R50 的 HD 上留下 −0.064/−0.019 的小幅同向改善，Dice 不改善，且在 U-Net SPARC 上直接反向（−0.80/+0.11）。**公开损失这一族已封口。**
- **唯一还在正方向上的**：FGR-Cross split 的 Dice（SPARC +0.21 / ZN +0.61），但 HD 没有兑现（+0.034 / −0.037）。
- **下一步**：换误差几何的新损失（OTBL 边界点集最优传输优先，CAHL 备选），不要再在 RHD/BCE/CVaR 这一族里调权重。
