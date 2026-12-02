# 已尝试方法 × 文献对照（导师评审用）

> 2026-12-02。范围：R50 + DecoderCup 两库（SPARC / Zhongnan）上已跑过的方法，以及它们的公开文献来源。
> 判定口径：单 seed 筛选；对 A0 基线看 ΔDice / ΔHD；双门槛 ΔDice ≥ +0.5 且 ΔHD ≤ −0.1。自研方法标「无直接论文」，公开方法标出处。
> **下表 split 行是 vs A0；split+损失行是 vs split（归因），避免把 split 的增益记到损失头上。**

## 1. R50 两库总表（按平均 ΔDice 排序）

| 方法（本项目叫法） | 类型 | 对应文献 | 出处 | SPARC ΔDice / ΔHD | ZN ΔDice / ΔHD | 平均 ΔDice / ΔHD | 判定 |
|---|---|---|---|---|---|---|---|
| **FGR-Cross split** | 自研 | 无直接论文；最近邻：FDFUNet、FreqFusion | — | **+0.21 / +0.034** | **+0.61 / −0.037** | **+0.41 / −0.0015** | 两库 Dice 为正；HD 混合，未过门槛 |
| split + RHD（sym, I6, w0.5） | 公开 | Regional Hausdorff Distance Losses | MLMI 2025 | +0.01 / −0.064 | −0.18 / −0.019 | −0.085 / **−0.0415** | **HD 两库同向改善；Dice 不改善（ZN −0.18）；未过门槛** |
| split + ABL | 公开 | Active Boundary Loss | AAAI 2022 | −0.31 / +0.015 | −0.09 / −0.017 | −0.20 / −0.001 | 失败 |
| split + RHD + 边界带 CE | 混合 | RHD + Kervadec Boundary | MLMI 2025 / MIDL 2019 | −0.24 / −0.030 | −0.23 / −0.005 | −0.235 / −0.0175 | 失败 |
| split + 边界带 CE | 自研变体 | 最近邻：Kervadec Boundary | MIDL 2019 / MedIA 2021 | −0.23 / −0.011 | −0.40 / +0.016 | −0.315 / +0.0025 | 失败 |
| CBAM（解码器四级输出端） | 公开 | CBAM | ECCV 2018 | +0.01 / +0.015 | +0.16 / −0.023 | +0.085 / −0.004 | 失败 |
| FreqDINO FGBR（四级全挂） | 公开 | FreqDINO / FGBR | arXiv 2512.11335（2025） | −0.09 / +0.001 | +0.09 / −0.011 | 0.00 / −0.005 | 失败 |
| AADL（间距感知 RHD topk） | 自研 | 无直接论文 | — | +0.03 / −0.046 | 未跑 | — | SPARC 对像素对照 ΔHD −0.011，失败 |

只跑过 SPARC、不能算“两库”的 R50 方法：

| 方法 | 类型 | 文献 | 出处 | SPARC ΔDice / ΔHD | 备注 |
|---|---|---|---|---|---|
| BDFR-Net DDBE×4（ACAM 关，Haar） | 公开 | BDFR-Net | MICCAI 2026（检索到，待正式出版） | +0.435 / −0.077 | SPARC 单库最佳结构臂，未过 0.5 门槛 |
| BDFR-Net 完整版（DDBE + ACAM） | 公开 | BDFR-Net | MICCAI 2026 | +0.33 左右 | SPARC 单库 |
| FreqFusion（ALPF+offset+AHPF） | 公开 | FreqFusion | NeurIPS 2024 | +0.083 | 噪声带 |
| FDFUNet FEM | 公开 | FDFUNet | Neural Networks 2024 | −0.098 | 负 |
| WRMM（WMREN 编码器/并联） | 公开 | WMREN | IJCAI 2025 | +0.108（对 r50 直连） | 低于 A0，不迁移 |
| SE / CBAM 类通道注意力 | 公开 | SE / CBAM | CVPR 2018 / ECCV 2018 | ≈0 | 噪声带 |
| ABF（Asymmetric Band Fusion） | 自研 | 无直接论文 | — | +0.037 | 噪声带 |

## 2. 按类型分开看

### 2.1 公开论文（复现 / 迁移，非本项目创新）

- **BDFR-Net**（MICCAI 2026，Zhang et al.）：DDBE 三支频率解耦 + ACAM；本项目只搬 DDBE，R50 上 SPARC +0.435 / HD −0.077，未过门槛。
- **FreqFusion**（NeurIPS 2024）：ALPF + offset + AHPF；R50 SPARC +0.083，噪声带。
- **FDFUNet**（Neural Networks 2024）：多尺度频域滤波 FEM；R50 SPARC −0.098，负。
- **WMREN**（IJCAI 2025）：WRMM / MLKM / WRDM；R50 上并联只比 r50 直连 +0.108，低于 A0。
- **FreqDINO / FGBR**（arXiv 2512.11335, 2025）：边界原型 K/V；两库均无增益。
- **CBAM**（ECCV 2018）、**SE**（CVPR 2018）：通道/空间注意力；强基线上零增益。
- **ABL**（AAAI 2022, arXiv 2102.02696）：8 方向主动边界损失；split 上两库均负。
- **RHD**（MLMI 2025, DOI 10.1007/978-3-032-09513-8_7）：区域 Hausdorff 距离损失；split 上两库 HD 同向改善，但未过 −0.1 门槛，且对 split 的 Dice 有负增量。
- **Boundary Loss**（Kervadec et al., MIDL 2019 / MedIA 2021）：边界距离加权；split 上无稳定增量。
- **CVaR**（Rockafellar & Uryasev, Journal of Risk 2000）：尾部风险度量；本项目是自研组合（`cvartail`），R50 上未过门槛。
- **TransUNet / DecoderCup**（Chen et al., arXiv 2102.04306, 2021）：A0 的 R50 + DecoderCup 底座，非创新。

### 2.2 自研 / 无直接论文（需要导师判断创新性）

- **FGR-Cross split**：本项目频率融合主线；两库 Dice 唯一稳定为正，但 HD 未兑现，且没有直接论文。
- **AADL**：间距感知 RHD top-k；有明确诊断依据（224 网格 sy/sx=0.665），但 SPARC 上对像素对照 ΔHD −0.011，失败。
- **ABF（Asymmetric Band Fusion）**：跨路非对称频带搬运；SPARC +0.037，噪声带。
- **边界带加权 CE**：自研变体，最近邻 Kervadec Boundary；失败。
- **attr / edge U-Net 批**：属性/边缘辅助监督；U-Net SPARC 四臂均未过 HD 门槛（attr_a0_ctrl HD 0.88 反而高于基线 0.849）。
- **A0 recipe**：训练配方，不是方法贡献。

## 3. 结论（给导师的一句话）

- **按 Dice**：FGR-Cross split 是两库平均最好的方法（+0.41），但它是自研模块，不是距离损失，且 HD 没有兑现。
- **按 HD/ASSD**：split + RHD 是唯一在 HD 上两库同向改善的损失（vs split −0.064 / −0.019），但 Dice 不改善（+0.01 / −0.18）、ASSD 混合（SPARC −0.004、ZN +0.002）；对 A0 的 +0.22 / +0.43 Dice 主要是 split 的贡献，不能记在 RHD 头上。未过门槛。
- **没有方法同时过 Dice 与 HD 双门槛**；公开的距离损失（RHD、Boundary、CVaR、ABL）在 R50 上都已试过，属于同一族“像素距离加权/聚合”，已封口。
- 若导师要求“提升 HD/ASSD 的新损失”，现有清单里没有可直接写进论文的创新项；下一步必须是**换误差几何**的新损失（OTBL 边界点集最优传输，或 CAHL 连通域），而不是再复现上述公开损失。
