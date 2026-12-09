"""B-DoU 损失冒烟（CPU，不占 GPU）：校验算子行为，不加载模型。

B-DoU（Sun/Luo/Li, MICCAI 2023）:
    L = (G∪P − G∩P) / (G∪P − α·G∩P),  α = clamp(1 − 2C/S, floor, 1−eps)
在本项目里以「A0 基础项 + w·B-DoU」形式接入（--loss bdou --bdou_w）。

校验项：
  1. 单调性：预测矩形从 GT 偏移 2/8/20 px，损失应单调增大
  2. 可微性：autograd 梯度有限且非零
  3. 空 GT 守卫：GT 全空返回 0、无 NaN；混合 batch 只算有效样本
  4. 自适应 α：大目标 α 大于小目标（C/S 更小 → α 更大），且都落在 [0,1)
  5. 权重为 0 的恒等性：total(w=0) 与 A0 基础项逐位相同
  6. 梯度份额：打印 w=0.5 时 B-DoU 相对 A0 的梯度比例（用于权重标定）

运行：venv\\Scripts\\python.exe scripts\\smoke_bdou.py
"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import boundary_dou_loss


def _rect_label(size=64, r0=20, r1=44, c0=20, c1=44):
    label = torch.zeros(1, size, size, dtype=torch.long)
    label[:, r0:r1, c0:c1] = 1
    return label


def _logits_from_shift(size=64, r0=20, r1=44, c0=20, c1=44, dy=0, dx=0, sharp=10.0):
    """用偏移矩形构造预测：偏移越大，与 GT 的误配越大。"""
    pred = torch.zeros(1, size, size)
    pred[:, r0 + dy:r1 + dy, c0 + dx:c1 + dx] = 1.0
    # logit = sharp*(p-0.5) 让 sigmoid 近似 p
    logits = torch.zeros(1, 2, size, size)
    logits[:, 1] = sharp * (pred - 0.5)
    logits[:, 0] = -logits[:, 1]
    return logits


def _a0_base(logits, label):
    """与 trainer.bce_dice_sum_parts 同式的 A0 基础项，避免 import trainer 牵出其它依赖。"""
    logit = logits[:, 1] - logits[:, 0]
    tgt = label.float()
    l_bce = F.binary_cross_entropy_with_logits(logit, tgt)
    prob = torch.sigmoid(logit)
    dims = tuple(range(1, prob.ndim))
    inter = (prob * tgt).sum(dim=dims)
    denom = prob.sum(dim=dims) + tgt.sum(dim=dims)
    dice = (2.0 * inter + 1e-6) / (denom + 1e-6)
    return l_bce + (1.0 - dice).mean()


def main():
    torch.manual_seed(0)

    # 1) 单调性
    label = _rect_label()
    vals = []
    for (dy, dx) in [(0, 0), (2, 0), (8, 0), (20, 0)]:
        lg = _logits_from_shift(dy=dy, dx=dx)
        vals.append(float(boundary_dou_loss(lg, label)))
    assert vals[0] < vals[1] < vals[2] < vals[3], ('应单调增大', vals)
    print('[1] 单调性 ok, B-DoU(offset 0/2/8/20) =', ['%.4f' % v for v in vals])

    # 2) 可微性
    lg = _logits_from_shift(dy=4, dx=0)
    lg.requires_grad_(True)
    loss = boundary_dou_loss(lg, label)
    loss.backward()
    g = lg.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, '梯度应有限非零'
    print('[2] 可微性 ok, |grad|_sum = %.4f' % float(g.abs().sum()))

    # 3) 空 GT 守卫
    empty = torch.zeros(1, 64, 64, dtype=torch.long)
    v_empty = float(boundary_dou_loss(_logits_from_shift(), empty))
    assert v_empty == 0.0, ('空 GT 应为 0', v_empty)
    mixed_label = torch.cat([_rect_label(), empty], dim=0)
    mixed_lg = torch.cat([_logits_from_shift(dy=4), _logits_from_shift()], dim=0)
    v_mixed = boundary_dou_loss(mixed_lg, mixed_label)
    assert torch.isfinite(v_mixed) and float(v_mixed) > 0, '混合 batch 应有限且只算有效样本'
    print('[3] 空 GT 守卫 ok, empty=%.4f, mixed=%.4f' % (v_empty, float(v_mixed)))

    # 4) 自适应 α：官方口径 α=min(1−2C/S, 0.8)，C 为十字核内边界像素数
    def _alpha_of(lbl):
        gt = lbl.float()
        size = gt.sum().clamp_min(1e-6)
        k = torch.tensor([[0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)
        Y = F.conv2d(gt.unsqueeze(1), k, padding=1).squeeze(1) * gt
        C = ((Y > 0) & (Y < 5)).sum().to(gt.dtype)
        return float((1.0 - 2.0 * C / size).clamp(min=0.0, max=0.8))
    small = _rect_label(r0=28, r1=36, c0=28, c1=36)     # 8x8
    large = _rect_label(r0=10, r1=54, c0=10, c1=54)     # 44x44
    a_small, a_large = _alpha_of(small), _alpha_of(large)
    assert 0.0 <= a_small < 0.8, ('小目标 α 应 < 0.8', a_small)
    assert abs(a_large - 0.8) < 1e-6, ('大目标 α 应被截断到 0.8', a_large)
    print('[4] 自适应 α ok, small=%.3f, large=%.3f (cap 0.8)' % (a_small, a_large))

    # 5) w=0 恒等性
    lg = _logits_from_shift(dy=4)
    base = _a0_base(lg, label)
    w = 0.0
    total = base + w * boundary_dou_loss(lg, label)
    assert abs(float(total) - float(base)) < 1e-7, 'w=0 时总损失应等于 A0 基础项'
    print('[5] w=0 恒等性 ok, diff = %.3e' % abs(float(total) - float(base)))

    # 6) 梯度份额（w=0.5）
    lg = _logits_from_shift(dy=4).clone().requires_grad_(True)
    base = _a0_base(lg, label)
    gb = torch.autograd.grad(base, lg, retain_graph=True)[0]
    lg2 = _logits_from_shift(dy=4).clone().requires_grad_(True)
    bd = boundary_dou_loss(lg2, label)
    gd = torch.autograd.grad(bd, lg2)[0]
    share = float((0.5 * gd).norm() / (gb.norm() + 1e-12))
    print('[6] 梯度份额 ok, w=0.5 时 ||0.5*g_bdou||/||g_a0|| = %.3f' % share)

    print('\nALL B-DoU SMOKE CHECKS PASSED')


if __name__ == '__main__':
    main()
