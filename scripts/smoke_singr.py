"""SiNGR（MICCAI 2024）接线冒烟：目标图取值域、完美预测损失≈0、梯度、耗时。

不占 GPU：全部在 CPU 上跑 8×224²，与训练同形状。
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import signed_geodesic_map, singr_loss_parts  # noqa: E402

torch.manual_seed(0)
B, H, W = 8, 224, 224
yy, xx = np.mgrid[0:H, 0:W]
gt = (((yy - 112.0) ** 2 / 40.0 ** 2 + (xx - 112.0) ** 2 / 70.0 ** 2) < 1)
label = torch.from_numpy(gt.astype(np.float32))[None, None].repeat(B, 1, 1, 1)
image = 0.5 + 0.4 * torch.from_numpy(gt.astype(np.float32))[None, None].repeat(B, 1, 1, 1)
image = image + 0.05 * torch.randn(B, 1, H, W)

t0 = time.time()
target = signed_geodesic_map(label, image)
dt = time.time() - t0
fg, bg = target > 0, target < 0
print('target: fg in [%.3f, %.3f], bg in [%.3f, %.3f], 8x224 target %.2fs'
      % (target[fg].min(), target[fg].max(), target[bg].min(), target[bg].max(), dt))
assert target[fg].min() >= 0.5 and target[fg].max() <= 1.0 + 1e-6
assert target[bg].min() >= -1.0 - 1e-6 and target[bg].max() <= -0.5 + 1e-6

# 空 GT：整图 -1（官方 transform 行为）
empty = signed_geodesic_map(torch.zeros(1, 1, H, W), torch.zeros(1, 1, H, W))
print('empty gt all -1:', bool((empty == -1).all()))

# 完美预测：logit = atanh(target) → 损失应≈0
logit = torch.atanh(target).clamp(-20, 20)
logit = torch.stack([-0.5 * logit, 0.5 * logit], dim=1).requires_grad_(True)
loss_perfect, abs_err = singr_loss_parts(logit, label, image)
print('perfect loss %.6f (abs %.6f)' % (loss_perfect.item(), abs_err.item()))
assert loss_perfect.item() < 1e-4

# 随机预测：损失为正、梯度有限非零
rand_logit = (torch.randn(B, 2, H, W) * 0.5).requires_grad_(True)
loss_rand, _ = singr_loss_parts(rand_logit, label, image)
loss_rand.backward()
g = rand_logit.grad
print('random loss %.4f, grad finite %s, grad sum %.3e'
      % (loss_rand.item(), bool(torch.isfinite(g).all()), g.abs().sum().item()))
assert loss_rand.item() > loss_perfect.item()
assert torch.isfinite(g).all() and g.abs().sum().item() > 0
print('ALL PASS')
