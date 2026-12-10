"""cbDice 接线冒烟：形状/有限性/梯度/量级/空 GT。"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from utils_cbdice import soft_cbdice_loss
from trainer import bce_dice_sum_parts

torch.manual_seed(0)
B, H, W = 2, 224, 224
label = torch.zeros(B, H, W, dtype=torch.long)
label[:, 60:150, 80:160] = 1          # 矩形前景
label[1, 90:120, 100:140] = 0         # 第二个样本挖个洞，制造骨架分支

logits = torch.randn(B, 2, H, W, requires_grad=True)
l_cb = soft_cbdice_loss(logits, label, iters=10)
base, _, _ = bce_dice_sum_parts(logits, label)
l_cb.backward()
g = logits.grad
print(f"cbdice={l_cb.item():.4f}  base={base.item():.4f}  finite={torch.isfinite(l_cb).item()}")
print(f"grad_norm={g.norm().item():.6f}  grad_finite={torch.isfinite(g).all().item()}")
print(f"cbdice/base={l_cb.item()/max(base.item(),1e-9):.2f}")

# 梯度占比标定：分别求两项的梯度范数，给出「占主损失 15%」时的建议权重
x_base = logits.detach().clone().requires_grad_(True)
x_cb = logits.detach().clone().requires_grad_(True)
bce_dice_sum_parts(x_base, label)[0].backward()
soft_cbdice_loss(x_cb, label, iters=10).backward()
g_base = x_base.grad.norm().item()
g_cb = x_cb.grad.norm().item()
w15 = 0.15 * g_base / max(g_cb, 1e-12)
print(f"g_base={g_base:.6f}  g_cb={g_cb:.6f}  w_for_15%={w15:.3f}")

# 空 GT 不应产生 NaN
logits2 = torch.randn(1, 2, H, W, requires_grad=True)
empty = torch.zeros(1, H, W, dtype=torch.long)
l2 = soft_cbdice_loss(logits2, empty)
l2.backward()
print(f"empty_gt cbdice={l2.item():.4f} finite={torch.isfinite(l2).item()} "
      f"grad_finite={torch.isfinite(logits2.grad).all().item()}")
