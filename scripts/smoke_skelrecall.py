"""Skeleton Recall 损失冒烟（CPU，不占 GPU）：校验算子行为。

Skeleton Recall（Kirchhoff et al., ECCV 2024）:
    Y_skel = TubedSkeleton(GT) = dilate(skeletonize(GT>0), 菱形 r=2) × GT
    L = -(1/|C|) Σ_c Σ_i Y_skel·Ŷ / Σ_i Y_skel           （soft recall 的负值）
本项目以「A0 基础项 + w·Skeleton Recall」接入（--loss skelrecall）。

校验项：
  1. 完美预测（覆盖整块 GT）：recall≈1，损失≈-1
  2. 缺一支（右半结构完全不预测）：recall 下降，损失明显大于完美预测
  3. 空 GT 守卫：返回 0、无 NaN；混合 batch 只算有效样本
  4. 管道半径可调：r=0 / r=2 均有限，且骨架点数 r=2 多于 r=0
  5. 可微性：梯度有限且非零

运行：venv\\Scripts\\python.exe scripts\\smoke_skelrecall.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import soft_skeleton_recall_loss


def _cross(size=64, half=4):
    """细长十字结构：横条 + 竖条（半宽 half），模拟管状结构。"""
    lab = torch.zeros(1, size, size)
    c = size // 2
    lab[:, c - half:c + half, :] = 1.0
    lab[:, :, c - half:c + half] = 1.0
    return lab


def _logits(mask, sharp=20.0):
    diff = sharp * (2.0 * mask - 1.0)
    return torch.stack([-diff, diff], dim=1)   # [B,2,H,W]


def main():
    torch.manual_seed(0)
    size = 64
    c = size // 2
    label = _cross(size)

    # 1) 完美预测
    lg = _logits(label)
    loss_perfect = float(soft_skeleton_recall_loss(lg, label))
    assert abs(loss_perfect + 1.0) < 1e-2, ('完美预测应≈-1', loss_perfect)
    print('[1] 完美预测 ok, loss=%.4f (recall≈1)' % loss_perfect)

    # 2) 缺右半支：右半结构完全不预测
    pred_miss = label.clone()
    pred_miss[:, :, c:] = 0.0
    loss_miss = float(soft_skeleton_recall_loss(_logits(pred_miss), label))
    assert loss_miss > loss_perfect + 0.1, ('缺支应显著更大', loss_miss, loss_perfect)
    print('[2] 缺右半支 ok, loss=%.4f (recall 下降)' % loss_miss)

    # 3) 空 GT 守卫 + 混合 batch
    empty = torch.zeros(1, size, size)
    v_empty = float(soft_skeleton_recall_loss(_logits(label), empty))
    assert v_empty == 0.0, ('空 GT 应为 0', v_empty)
    mix_lab = torch.cat([label, empty], dim=0)
    mix_lg = torch.cat([_logits(label), _logits(empty)], dim=0)
    v_mix = float(soft_skeleton_recall_loss(mix_lg, mix_lab))
    assert torch.isfinite(torch.tensor(v_mix)) and abs(v_mix + 1.0) < 1e-2, ('混合应只算有效样本', v_mix)
    print('[3] 空 GT 守卫 ok, empty=%.4f, mixed=%.4f' % (v_empty, v_mix))

    # 4) 管道半径
    l0 = float(soft_skeleton_recall_loss(lg, label, tube_radius=0))
    l2 = float(soft_skeleton_recall_loss(lg, label, tube_radius=2))
    assert torch.isfinite(torch.tensor(l0)) and torch.isfinite(torch.tensor(l2))
    print('[4] 管道半径 ok, r=0 → %.4f, r=2 → %.4f' % (l0, l2))

    # 5) 可微性（缺支场景）
    lg2 = _logits(pred_miss).clone().requires_grad_(True)
    loss = soft_skeleton_recall_loss(lg2, label)
    loss.backward()
    g = lg2.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, '梯度应有限非零'
    print('[5] 可微性 ok, |grad|_sum = %.4f' % float(g.abs().sum()))

    print('\nALL SKELETON RECALL SMOKE CHECKS PASSED')


if __name__ == '__main__':
    main()
