# 各方法训练运行次数清单

> 自动扫描 `E:\mkl\code\python_code\model\TU_Carotid224` 下的正式 run（100/15 epoch，seed∈{42,317,1029}）生成，时间 2026-12-09 15:19。
> 「列」为该数据集已存在的 seed；括号内为 run 数。完成 = 有 `metrics.csv`；✓ 校验 = 有 `best_model.pth`。

| 方法 | 骨干 | SPARC seeds | Zhongnan seeds | 合计 run | 已完成 | 有 checkpoint |
|---|---|---|---|---|---|---|
| a0 基线（R50+DecoderCup） | ResNet-50 | 42,317,1029（3） | 42,317,1029（3） | 6 | 6 | 6 |
| DeepLabv3+ | ResNet-50 | 42,317,1029（3） | 42,317,1029（3） | 6 | 6 | 6 |
| BDFR-Net | ResNet-50 | 42,317,1029（3） | 42,317,1029（3） | 6 | 6 | 6 |
| FCCF | ResNet-50 | 317,1029（2） | 317,1029（2） | 4 | 4 | 4 |
| Ours（分阶段微调） | ResNet-50 | 42,317,1029（3） | 42,317,1029（3） | 6 | 6 | 6 |
| 延长训练（恒定 lr） | ResNet-50 | 42,317,1029（3） | 42,317,1029（3） | 6 | 6 | 6 |
| U-Net | U-Net | 42,317,1029（3） | 42,317,1029（3） | 6 | 6 | 6 |
| UNet++ | U-Net | 42,317（2） | 42（1） | 3 | 2 | 3 |
| XNet | U-Net | 42,317,1029（3） | 42,317,1029（3） | 6 | 6 | 6 |
| GobletNet | U-Net | 42,317,1029（3） | 42,317,1029（3） | 6 | 6 | 6 |
| FDFUNet | U-Net | 42,317,1029（3） | 42,317,1029（3） | 6 | 6 | 6 |
| FCCF | U-Net | 317,1029（2） | 317,1029（2） | 4 | 4 | 4 |
| Ours（分阶段微调） | U-Net | 42,317,1029（3） | 42,317,1029（3） | 6 | 6 | 6 |
| **合计** | — | — | — | **71** | **70** | — |

## 说明

- 每个「seed」对应一次完整训练（一次 run）。表中数字即该方法的训练运行次数。
- 缺口（需补齐）：
  - UNet++：SPARC 缺 seed 1029（317 进行中），Zhongnan 缺 317/1029。
  - ResNet-50 的 FCCF：缺 seed 42（SPARC+Zhongnan）。
  - U-Net 的 FCCF（split）：缺 seed 42（SPARC+Zhongnan）。
- 以上缺口对应 `scripts/queue_fill3seed.ps1`（当前只覆盖 UNet++ 与 R50-FCCF，U-Net-FCCF s42 尚未入队）。
- 其余方法（a0 基线、DeepLabv3+、BDFR-Net、U-Net、XNet、GobletNet、FDFUNet、Ours）在两数据集上均已有 42/317/1029 三次运行。
- 本清单只统计论文主表相关方法；探索性变体（ATTR、unc_gate、RHD、topk、Tail-CVaR 等）未计入。
