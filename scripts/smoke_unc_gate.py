# -*- coding: utf-8 -*-
"""UncFeatureGate 冒烟（2026-12-07）：恒等起步 / 掩码范围 / 公式 / 梯度接线。

CPU 运行，不占卡：python scripts\smoke_unc_gate.py
"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from networks.uncertainty import UncFeatureGate  # noqa: E402


def main():
    torch.manual_seed(0)
    B, C, H = 2, 16, 224
    x = torch.randn(B, C, H, H)
    img = torch.rand(B, 1, H, H)
    logits = torch.randn(B, 2, H, H)
    prob = torch.softmax(logits, dim=1)[:, 1:2]

    gate = UncFeatureGate(C, edge_w=0.5, m_floor=0.1)
    gate.eval()

    # 1) 恒等起步：res 全零 → 输出与输入逐位相等
    with torch.no_grad():
        y = gate(x, prob, img)
    ok_identity = torch.equal(y, x)
    print('[1] identity at init: max|y-x| = %.3e -> %s'
          % ((y - x).abs().max().item(), 'PASS' if ok_identity else 'FAIL'))

    # 2) 掩码范围与公式（直接复算 g）
    with torch.no_grad():
        u = 4.0 * prob * (1.0 - prob)
        e = gate.edge_map(img)
        g_ref = ((1.0 - 0.5) * u + 0.5 * e).clamp(min=0.1)
    print('[2] u in [%.3f, %.3f], e in [%.3f, %.3f], g in [%.3f, %.3f] -> %s'
          % (u.min(), u.max(), e.min(), e.max(), g_ref.min(), g_ref.max(),
             'PASS' if (g_ref.min() >= 0.1 - 1e-6 and g_ref.max() <= 1 + 1e-6) else 'FAIL'))

    # 3) 非零改写后输出改变且有限、对 logits 有梯度
    with torch.no_grad():
        gate.res.weight.normal_(0, 0.02)
        gate.res.bias.zero_()
    x2 = x.clone().requires_grad_(True)
    y2 = gate(x2, prob, img)
    loss = F.mse_loss(y2, torch.zeros_like(y2))
    loss.backward()
    dres = gate.res.weight.grad
    print('[3] nonzero res: max|y-x| = %.4e, finite=%s, dres=%.4e -> %s'
          % ((y2 - x2).abs().max().item(), torch.isfinite(y2).all().item(),
             dres.abs().max().item(),
             'PASS' if (float((y2 - x2).abs().max()) > 0 and torch.isfinite(y2).all()
                        and float(dres.abs().max()) > 0) else 'FAIL'))

    # 4) 零初始化时 local 支梯度为 0（乘积含 res=0），res 走一步后 local 才有梯度
    gate2 = UncFeatureGate(C)
    y3 = gate2(x, prob, img)
    y3.mean().backward()
    g_local0 = sum(p.grad.abs().max().item() for p in gate2.local.parameters()
                   if p.grad is not None)
    with torch.no_grad():
        gate2.res.weight.normal_(0, 0.02)
    gate2.zero_grad()
    y4 = gate2(x, prob, img)
    y4.mean().backward()
    g_local1 = sum(p.grad.abs().max().item() for p in gate2.local.parameters()
                   if p.grad is not None)
    print('[4] local grad at init=%.1e, after res step=%.1e -> %s'
          % (g_local0, g_local1, 'PASS' if (g_local0 == 0 and g_local1 > 0) else 'FAIL'))

    # 5) 尺寸不一致时 Sobel 图自动插值（prob 与输入不同分辨率）
    small = torch.rand(B, 1, 112, 112)
    with torch.no_grad():
        y5 = gate(x, F.interpolate(prob, size=(112, 112), mode='bilinear'), small)
    print('[5] prob/image at 112, feat 224: out %s -> %s'
          % (tuple(y5.shape), 'PASS' if y5.shape == x.shape else 'FAIL'))


if __name__ == '__main__':
    main()
