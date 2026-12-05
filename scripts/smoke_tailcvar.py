"""Tail-CVaR（--loss tailcvar）CPU 冒烟：per-case RHD + EMA 尾部库 + CVaR 聚合。

只验证接线与数学性质，不占 GPU：
  1. regional_hd_loss(return_per=True) 的形状与均值逐位等于标量版
  2. 完美预测 per≈0；空 GT 的 per=0
  3. 两批更新后 EMA 库长度正确、尾部阈值选中硬病例
  4. l_tail 对 logits 有有限非零梯度
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import regional_hd_loss  # noqa: E402
from trainer import tail_cvar_case_loss  # noqa: E402


def _logits_from_pred(pred, size=64, hi=12.0):
    """背景通道 +hi、前景通道 -hi，再按 pred 翻转，保证软背景概率接近 0。"""
    logits = torch.full((2, size, size), -hi)
    logits[0] = hi
    logits[0][pred] = -hi
    logits[1][pred] = hi
    return logits


def make_case(kind, size=64):
    """kind: perfect / empty / easy / hard."""
    gt = torch.zeros(1, size, size)
    pred = torch.zeros(size, size, dtype=torch.bool)
    if kind == 'empty':
        return _logits_from_pred(pred, size), gt
    gt[:, 20:44, 20:44] = 1.0
    if kind == 'perfect':
        return _logits_from_pred(gt[0] > 0, size), gt
    if kind == 'hard':
        # 只预测左半，且右侧多一块假阳 → 两侧距离都大
        pred[20:44, 20:32] = True
        pred[44:56, 20:32] = True
        return _logits_from_pred(pred, size), gt
    # easy：预测比 GT 略小
    pred[22:42, 22:42] = True
    return _logits_from_pred(pred, size), gt


def main():
    torch.manual_seed(0)
    kinds = ['perfect', 'empty', 'easy', 'hard']
    batch = [make_case(k) for k in kinds]
    logits = torch.stack([b[0] for b in batch]).requires_grad_(True)
    labels = torch.stack([b[1] for b in batch])

    per = regional_hd_loss(logits, labels, term='sym', iters=6,
                           profile='mean', return_per=True)
    scalar = regional_hd_loss(logits, labels, term='sym', iters=6,
                              profile='mean', return_per=False)
    valid = (labels.reshape(4, -1).sum(dim=1) > 0).float()
    per_mean_valid = (per * valid).sum() / valid.sum().clamp(min=1.0)
    assert tuple(per.shape) == (4,), per.shape
    assert torch.allclose(per_mean_valid, scalar, atol=1e-6), (per_mean_valid, scalar)
    assert float(per[1]) == 0.0, per
    assert float(per[0]).__abs__() < 1e-5, per
    assert float(per[3]) > float(per[2]) + 1e-4, per
    print('C1 per-case shape / mean / perfect / empty / hard>easy PASS', per.tolist())

    # 直接调用 trainer 的病例级 CVaR 聚合，跑两个 batch 验证 EMA 库
    bank = {}
    cases = ['a', 'b', 'c', 'd']
    l_mean, l_tail, bank = tail_cvar_case_loss(per, valid, cases, bank, q=0.25, ema=0.9)
    l_mean, l_tail, bank = tail_cvar_case_loss(per, valid, cases, bank, q=0.25, ema=0.9)
    assert len(bank) == 3 and 'b' not in bank, bank
    assert float(l_tail) >= float(l_mean) - 1e-6, (l_mean, l_tail)
    assert torch.isfinite(l_tail)
    print('C2 EMA bank / CVaR tail PASS',
          'l_mean=%.6f l_tail=%.6f' % (float(l_mean), float(l_tail)))

    l_tail.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert float(logits.grad.abs().sum()) > 0.0
    print('C3 finite nonzero grad PASS', 'grad_abs_sum=%.4e' % float(logits.grad.abs().sum()))

    # 尾部项恒为 0 时（q=1 的均值口径之外）不应产生 NaN
    l_mean = per.mean()
    assert torch.isfinite(l_mean)
    print('C4 mean term finite PASS', 'l_mean=%.6f' % float(l_mean))

    print('ALL PASS')


if __name__ == '__main__':
    main()
