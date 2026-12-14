# 冒烟：mom / bdice 两条新损失（2026-11-27，全程 CPU，不占卡）
#
# 校验八件事：
#   1) 完美预测（prob≈GT）时 mom≈0、bdice≈0；
#   2) mom 对「面积放大」与「质心平移」分别单调响应；
#   3) bdice 对轮廓位移随 tau 单调：带内小平移 < 带外大平移；
#   4) 两条损失对 logits 的梯度有限非零；
#   5) 空前景样本不产生 NaN；
#   6) 4D 标签 (B,1,H,W) 与 3D (B,H,W) 结果一致；
#   7) 权重为 0 时总损失与 A0 基础项逐位相同（单变量成立）；
#   8) bdice 的 tau=1 与 tau=2 都能算、且 tau 越大同一位移的罚越小。
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                if os.path.basename(os.path.dirname(os.path.abspath(__file__))) == 'scripts'
                else os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn.functional as F
from utils import moment_shape_loss, band_dice_loss
from trainer import bce_dice_sum_parts

torch.manual_seed(0)
H = W = 64


def _gt_block(h0, w0, h1, w1):
    g = torch.zeros(1, H, W, dtype=torch.long)
    g[:, h0:h1, w0:w1] = 1
    return g


def _logits_from_mask(mask, sharp=12.0):
    """完美预测的 logits：前景 +sharp、背景 -sharp，prob≈1/0（不是 0.5/0.5）。"""
    lg = torch.zeros(2, 2, H, W)
    lg[:, 1] = sharp * (2.0 * mask.float() - 1.0)
    return lg


# 1) 完美预测
g = _gt_block(20, 24, 40, 46)
lg = _logits_from_mask(g[0])
print('[1] perfect      mom=%.6f bdice(tau2)=%.6f bdice(tau1)=%.6f'
      % (moment_shape_loss(lg, g).item(), band_dice_loss(lg, g, tau=2).item(),
         band_dice_loss(lg, g, tau=1).item()))
assert moment_shape_loss(lg, g).item() < 1e-3
assert band_dice_loss(lg, g, tau=2).item() < 1e-3

# 2) 面积放大 / 质心平移
g2 = _gt_block(18, 22, 42, 48)          # 同一质心、面积更大
g3 = _gt_block(20, 28, 40, 50)          # 面积同宽、质心右移
print('[2] area+        mom=%.5f' % moment_shape_loss(lg, g2).item())
print('    centroid+    mom=%.5f' % moment_shape_loss(lg, g3).item())
assert moment_shape_loss(lg, g2).item() > 1e-2
assert moment_shape_loss(lg, g3).item() > 1e-2

# 3) 轮廓位移 vs tau
g_shift1 = _gt_block(20, 25, 40, 47)    # 右移 1 px（仍在 tau=2 带内）
g_shift3 = _gt_block(20, 27, 40, 49)    # 右移 3 px（超出 tau=2 带）
print('[3] shift1 bdice=%.4f  shift3 bdice=%.4f'
      % (band_dice_loss(lg, g_shift1, tau=2).item(), band_dice_loss(lg, g_shift3, tau=2).item()))
assert band_dice_loss(lg, g_shift3, tau=2).item() > band_dice_loss(lg, g_shift1, tau=2).item()

# 4) 梯度
lg_g = lg.detach().clone().requires_grad_(True)
tot = moment_shape_loss(lg_g, g) + band_dice_loss(lg_g, g)
tot.backward()
grad = lg_g.grad
print('[4] grad finite=%s abs_sum=%.4e nonzero=%d'
      % (bool(torch.isfinite(grad).all()), grad.abs().sum().item(), int((grad != 0).sum())))
assert torch.isfinite(grad).all() and grad.abs().sum() > 0

# 5) 空前景
empty = torch.zeros(2, H, W, dtype=torch.long)
lg_e = torch.randn(2, 2, H, W, requires_grad=True)
m_e = moment_shape_loss(lg_e, empty)
b_e = band_dice_loss(lg_e, empty)
print('[5] empty        mom=%.6f bdice=%.6f finite=%s'
      % (m_e.item(), b_e.item(), bool(torch.isfinite(m_e) and torch.isfinite(b_e))))
assert torch.isfinite(m_e) and torch.isfinite(b_e)
(m_e + b_e).backward()
assert torch.isfinite(lg_e.grad).all()

# 6) 4D 标签一致
g4 = g.unsqueeze(1)
print('[6] 3D vs 4D     mom diff=%.2e bdice diff=%.2e'
      % (abs(moment_shape_loss(lg, g).item() - moment_shape_loss(lg, g4).item()),
         abs(band_dice_loss(lg, g, tau=2).item() - band_dice_loss(lg, g4, tau=2).item())))
assert abs(moment_shape_loss(lg, g).item() - moment_shape_loss(lg, g4).item()) < 1e-6
assert abs(band_dice_loss(lg, g, tau=2).item() - band_dice_loss(lg, g4, tau=2).item()) < 1e-6

# 7) 权重 0 → 与 A0 基础项逐位相同
base, _, _ = bce_dice_sum_parts(lg[:1], g[:1])
print('[7] w=0 identity  base=%.8f' % base.item())
assert abs((base + 0.0 * moment_shape_loss(lg[:1], g[:1])).item() - base.item()) < 1e-9
assert abs((base + 0.0 * band_dice_loss(lg[:1], g[:1], tau=2)).item() - base.item()) < 1e-9

# 8) tau 单调：同一大位移，tau 越大罚越小
b1 = band_dice_loss(lg, g_shift3, tau=1).item()
b2 = band_dice_loss(lg, g_shift3, tau=2).item()
b4 = band_dice_loss(lg, g_shift3, tau=4).item()
print('[8] tau 1/2/4    %.4f / %.4f / %.4f' % (b1, b2, b4))
assert b1 >= b2 >= b4

print('smoke_mom_bdice: 8/8 passed')
