"""DNA-TLoss 接线冒烟（CPU）：ν 正性、λ 初值、损失有限、两路梯度、多尺度形状。"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import DNATLoss  # noqa: E402

torch.manual_seed(0)
B, H, W = 4, 224, 224
label = torch.zeros(B, 1, H, W)
label[:, :, 60:160, 70:150] = 1.0
image = 0.5 + 0.4 * label + 0.05 * torch.randn(B, 1, H, W)

loss_fn = DNATLoss(size=224)
logits = (torch.randn(B, 2, H, W) * 0.5).requires_grad_(True)
total, l_abs = loss_fn(logits, label, image)
total.backward()

nu = loss_fn.nu_pred(image)
print('nu: min %.3f max %.3f' % (nu.min().item(), nu.max().item()))
print('lambda init all zero:',
      all(bool((p == 0).all()) for p in loss_fn.lams.parameters()),
      'shapes', [tuple(p.shape[-2:]) for p in loss_fn.lams.parameters()])
print('loss %.4f | abs %.4f' % (total.item(), l_abs.item()))
assert nu.min().item() > 0
assert torch.isfinite(total)
assert logits.grad is not None and torch.isfinite(logits.grad).all()
assert logits.grad.abs().sum().item() > 0
g_loss = torch.cat([p.grad.reshape(-1) for p in loss_fn.parameters() if p.grad is not None])
print('loss-param grad finite %s, nonzero %s'
      % (bool(torch.isfinite(g_loss).all()), bool(g_loss.abs().sum() > 0)))
assert torch.isfinite(g_loss).all() and g_loss.abs().sum().item() > 0

# 完美预测（p=gt 且 λ=0）时，单尺度损失应等于常数项（≈0.9/像素）
with torch.no_grad():
    perfect = torch.zeros(B, 2, H, W)
    perfect[:, 1] = 20.0 * label[:, 0]
    perfect[:, 0] = 20.0 * (1.0 - label[:, 0])
    l_perfect, _ = loss_fn(perfect, label, image)
print('perfect loss %.4f' % l_perfect.item())
# 完美预测时只剩 Student's t 的归一化常数项（Σw≈1.8 × ≈1.2），应低于 3
assert l_perfect.item() < 3.0
print('ALL PASS')
