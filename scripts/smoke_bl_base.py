# 冒烟：--loss boundary 的 --bl_base 口径（2026-11-27）
#
# 校验四件事：
#   1) base=bce_dice_sum, bl_w=0 与 A0 基础项 bce_dice_sum_parts 逐位相同；
#   2) base=ce_dice,     bl_w=0 与历史 0.5CE+0.5Dice 逐位相同（向后兼容）；
#   3) base=bce_dice_sum, bl_w=5 有限、大于主项、对 logits 有非零有限梯度；
#   4) 空前景 batch 不产生 NaN。
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn.functional as F
from torch.nn.modules.loss import CrossEntropyLoss
from utils import DiceLoss, BoundaryLoss
from trainer import bce_dice_sum_parts, boundary_seg_loss_parts, boundary_weight_at

torch.manual_seed(0)
ce = CrossEntropyLoss()
dice = DiceLoss(2)
bl = BoundaryLoss()

logits = torch.randn(2, 2, 32, 32, requires_grad=True)
label = torch.zeros(2, 32, 32, dtype=torch.long)
label[:, 8:20, 8:20] = 1   # 每例一块前景

# 1) A0 基础项恒等
total, _ = boundary_seg_loss_parts(logits, label, 'bce_dice_sum', bl, 0.0, ce, dice)
ref, _, _ = bce_dice_sum_parts(logits, label)
print('[1] bce_dice_sum + bl_w=0 : %.8f vs %.8f  diff=%.3e'
      % (total.item(), ref.item(), abs(total.item() - ref.item())))
assert abs(total.item() - ref.item()) < 1e-7

# 2) 历史 ce_dice 恒等
total2, _ = boundary_seg_loss_parts(logits, label, 'ce_dice', bl, 0.0, ce, dice)
l_ce = ce(logits, label)
ref2 = 0.5 * l_ce + 0.5 * dice(logits, label, softmax=True)
print('[2] ce_dice + bl_w=0      : %.8f vs %.8f  diff=%.3e'
      % (total2.item(), ref2.item(), abs(total2.item() - ref2.item())))
assert abs(total2.item() - ref2.item()) < 1e-7

# 3) 加边界项
logits3 = logits.detach().clone().requires_grad_(True)
total3, _ = boundary_seg_loss_parts(logits3, label, 'bce_dice_sum', bl, 5.0, ce, dice)
main3, _, _ = bce_dice_sum_parts(logits3, label)
print('[3] bce_dice_sum + bl_w=5  : total=%.4f main=%.4f' % (total3.item(), main3.item()))
assert torch.isfinite(total3) and total3.item() > main3.item()
total3.backward()
g = logits3.grad
print('    grad finite=%s  abs_sum=%.4e  nonzero=%d'
      % (bool(torch.isfinite(g).all()), g.abs().sum().item(), int((g != 0).sum())))
assert torch.isfinite(g).all() and g.abs().sum() > 0

# 4) 空前景
empty = torch.zeros(1, 32, 32, dtype=torch.long)
logits4 = torch.randn(1, 2, 32, 32, requires_grad=True)
total4, _ = boundary_seg_loss_parts(logits4, empty, 'bce_dice_sum', bl, 5.0, ce, dice)
print('[4] empty foreground      : %.6f finite=%s' % (total4.item(), bool(torch.isfinite(total4))))
assert torch.isfinite(total4)
total4.backward()
assert torch.isfinite(logits4.grad).all()

print('PASS: --bl_base 口径 4/4')

# 5) 动态权重曲线（导师要求：起始小、末段大）
w_const = [boundary_weight_at(e, 100, 'const', 0.0, 5.0) for e in (0, 50, 99)]
w_lin = [boundary_weight_at(e, 100, 'linear', 0.0, 5.0, 0.05, 0.65) for e in (0, 5, 35, 69, 99)]
w_cos = [boundary_weight_at(e, 100, 'cosine', 0.0, 5.0, 0.05, 0.65) for e in (0, 5, 35, 69, 99)]
print('[5] const  : %s' % [round(x, 3) for x in w_const])
print('    linear : %s' % [round(x, 3) for x in w_lin])
print('    cosine : %s' % [round(x, 3) for x in w_cos])
assert w_const == [5.0, 5.0, 5.0]
assert w_lin[0] == 0.0 and w_lin[1] < 0.05
assert w_lin[2] > 0 and w_lin[2] < 5.0
assert w_lin[3] <= 5.0 and w_lin[4] == 5.0
assert all(w_lin[i] <= w_lin[i + 1] for i in range(len(w_lin) - 1))
assert 2.0 < w_cos[2] < 3.0 and abs(w_cos[4] - 5.0) < 1e-6
assert all(w_cos[i] <= w_cos[i + 1] for i in range(len(w_cos) - 1))
print('PASS: --bl_sched 曲线 5/5')

