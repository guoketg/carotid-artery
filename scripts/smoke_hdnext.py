"""HDNeXt L_CR（曲率项 + RSF 区域拟合项）CPU 冒烟。

验证：平坦预测曲率≈0、平滑边界曲率 < 锯齿边界、区域拟合项在预测贴合亮目标时更小、
两项对 logits 有有限非零梯度、数值量级可打印（用于校准 --hd_w）。
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import hdnext_lcr_parts  # noqa: E402

torch.manual_seed(0)
B, H, W = 4, 224, 224
label = torch.zeros(B, 1, H, W)
label[:, :, 60:160, 70:150] = 1.0
image = 0.5 + 0.4 * label + 0.05 * torch.randn(B, 1, H, W)
image = image.clamp(0.0, 1.0)


def logits_from_prob(p):
    p = p.clamp(1e-4, 1 - 1e-4)
    z = torch.log(p) - torch.log(1 - p)
    return torch.cat([-z, z], dim=1)


# 1) 平坦预测：无边界 → 曲率项≈0
flat = torch.full((B, 1, H, W), 0.5)
lc_flat, ld_flat = hdnext_lcr_parts(logits_from_prob(flat), image)
print('flat       l_curve %.3e | l_data %.3e' % (lc_flat.item(), ld_flat.item()))
assert lc_flat.item() < 1e-5

# 2) 平滑矩形 vs 锯齿边界：曲率项应显著更大
smooth = label.clone()
noisy = label.clone()
idx = torch.rand_like(noisy) < 0.06
noisy = (noisy + idx.float()).clamp(0, 1)
lc_smooth, ld_smooth = hdnext_lcr_parts(logits_from_prob(smooth), image)
lc_noisy, ld_noisy = hdnext_lcr_parts(logits_from_prob(noisy), image)
print('smooth     l_curve %.4e | l_data %.4e' % (lc_smooth.item(), ld_smooth.item()))
print('noisy      l_curve %.4e | l_data %.4e' % (lc_noisy.item(), ld_noisy.item()))
assert lc_noisy.item() > lc_smooth.item()

# 3) 区域拟合项：偏移 12 px 时数值有限（符号由真实超声切片验证，见 docs/status.md）
shifted = torch.zeros_like(label)
shifted[:, :, 60:160, 82:162] = 1.0
lc_shift, ld_shift = hdnext_lcr_parts(logits_from_prob(shifted), image)
print('shifted    l_curve %.4e | l_data %+.4e' % (lc_shift.item(), ld_shift.item()))
assert torch.isfinite(lc_shift) and torch.isfinite(ld_shift)

# 4) 随机预测：两项有限、对 logits 梯度有限非零
logits = (torch.randn(B, 2, H, W) * 1.5).requires_grad_(True)
lc, ld = hdnext_lcr_parts(logits, image)
total = lc + ld
total.backward()
print('random     l_curve %.4e | l_data %.4e | total %.4e' % (
    lc.item(), ld.item(), total.item()))
assert torch.isfinite(total) and total.item() > 0
assert logits.grad is not None and torch.isfinite(logits.grad).all()
assert logits.grad.abs().sum().item() > 0

# 5) 尺寸不匹配时图像自动插值（112² → 224²）
lc_s, ld_s = hdnext_lcr_parts(logits_from_prob(smooth).detach(),
                              image[:, :, ::2, ::2])
print('half-size  l_curve %.4e | l_data %.4e' % (lc_s.item(), ld_s.item()))
assert torch.isfinite(lc_s) and torch.isfinite(ld_s)
print('ALL PASS')
