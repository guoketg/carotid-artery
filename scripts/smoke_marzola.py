"""Marzola et al. (IEEE IUS 2023) 公共支撑损失 CPU 冒烟。

覆盖：GDL/CDL 的完美解与空预测、公共支撑 M 的列语义、边界项符号、
temporal 权重「各项份额 = P_i」的恒等式、梯度有限非零、train.py 接线。
"""
import os
import subprocess
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import (common_support_mask, generalized_dice_loss,  # noqa: E402
                   boundary_loss_common_support, marzola_loss_parts)

torch.manual_seed(0)
B, H, W = 4, 224, 224
gt = torch.zeros(B, 1, H, W)
gt[:, :, 60:160, 70:150] = 1.0


def logits_from_prob(p):
    if p.dim() == 3:
        p = p.unsqueeze(1)          # (B,H,W) -> (B,1,H,W)
    p = p.clamp(1e-4, 1 - 1e-4)
    z = torch.log(p) - torch.log(1 - p)
    return torch.cat([-z, z], dim=1)


gt2 = gt[:, 0]

# 1) 完美预测：三项都应为最小（GDL/CDL≈0，BL<0：GT 内部 φ<0）
perfect = (gt2 > 0.5).float()
total, l_gdl, l_cdl, l_bl = marzola_loss_parts(logits_from_prob(perfect), gt)
print('perfect    gdl %.3e  cdl %.3e  bl %.3e' % (l_gdl, l_cdl, l_bl))
assert l_gdl.item() < 1e-4 and l_cdl.item() < 1e-4 and abs(l_bl.item()) < 1e-5

# 2) 空预测：公共支撑 M 为空 → CDL 必须退化为 GDL（否则零梯度死锁）
empty = torch.zeros_like(gt2)
m_empty = common_support_mask(empty, gt2)
assert m_empty.sum().item() == 0
_, l_gdl_e, l_cdl_e, l_bl_e = marzola_loss_parts(logits_from_prob(empty), gt)
print('empty      gdl %.4f  cdl %.4f  bl %.4f' % (l_gdl_e, l_cdl_e, l_bl_e))
assert abs(l_gdl_e.item() - l_cdl_e.item()) < 1e-6 and l_gdl_e.item() > 0.5
assert l_bl_e.item() > 0

# 3) 公共支撑的列语义：列范围与 GT 不重叠 → M=0；重叠 → M=GT 列数
far = torch.zeros_like(gt2)
far[:, 60:160, 170:200] = 1.0
assert common_support_mask(far, gt2).sum().item() == 0
m = common_support_mask(perfect, gt2)
print('mask       sum %d  (expect %d = B*H*80)' % (m.sum().item(), B * H * 80))
assert m.sum().item() == B * H * 80

# 4) 半幅预测（只盖住 GT 的一半列）：CDL 只在前半公共支撑上算，值有限
half = torch.zeros_like(gt2)
half[:, 60:160, 70:110] = 1.0
m_half = common_support_mask(half, gt2)
_, l_gdl_h, l_cdl_h, l_bl_h = marzola_loss_parts(logits_from_prob(half), gt)
print('half       gdl %.4f  cdl %.4f  bl %+.4f  mask %d'
      % (l_gdl_h, l_cdl_h, l_bl_h, m_half.sum().item()))
# 漏掉的右半列不在公共支撑内 → CDL 视其为 0（原文设计：只罚双方都覆盖的列），
# 这正是它可能对本任务「厚斑块」不利的地方，留给训练臂去实测。
assert 0.0 < l_gdl_h.item() < 1.0 and l_cdl_h.item() < 1e-6
assert torch.isfinite(l_bl_h)

# 5) temporal 权重恒等式：w_i = P_i·Tot/L_i ⇒ w_i·L_i/total = P_i
probs = torch.rand(B, H, W)
probs = 0.5 * probs + 0.5 * perfect
with torch.no_grad():
    _, lg, lc, lb = marzola_loss_parts(logits_from_prob(probs), gt)
for p in ((0.25, 0.75, 0.0), (0.1, 0.2, 0.7)):
    losses = [lg.item(), lc.item(), lb.item()]
    active = [i for i, pi in enumerate(p) if pi > 0]
    tot = sum(losses[i] for i in active) + 1e-8
    w = [pi * tot / (losses[i] + 1e-8) if pi > 0 else 0.0 for i, pi in enumerate(p)]
    total = sum(wi * li for wi, li in zip(w, losses))
    shares = [wi * li / total for wi, li in zip(w, losses)]
    print('weights P=%s -> w=%s shares=%s' % (p, ['%.3f' % x for x in w],
                                              ['%.3f' % x for x in shares]))
    for i in range(3):
        assert abs(shares[i] - p[i]) < 1e-4, (shares, p)
    assert abs(total - tot) < 1e-3

# 6) 随机预测：有限、对 logits 梯度非零（cdl 与 temporal 两种权重口径）
for w in ((0.0, 1.0, 0.0), (1.0, 1.0, 1.0)):
    logits = (torch.randn(B, 2, H, W) * 1.5).requires_grad_(True)
    total, _, _, _ = marzola_loss_parts(logits, gt, weights=w)
    total.backward()
    print('random     w=%s total %.4f  grad_norm %.4f'
          % (w, total.item(), logits.grad.abs().sum().item()))
    assert torch.isfinite(total) and total.item() > 0
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum().item() > 0

# 7) train.py 接线：--loss 里有 marzola，参数被注册
train_py = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'train.py')
help_txt = subprocess.run([sys.executable, train_py, '--help'], capture_output=True,
                          text=True, encoding='utf-8', errors='ignore').stdout
for token in ('marzola', '--mz_mode', '--mz_stage1', '--mz_stage2'):
    assert token in help_txt, token
print('train.py   help contains marzola args')
print('ALL PASS')
