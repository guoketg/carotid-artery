"""三项文献族附加损失的冒烟（2026-11-28）：Poly-1 / 软周长 / 边缘梯度对齐。

检查项：
  [1] 默认关闭时三者都不参与（由命令行权重 0 保证，这里只验函数本身行为）
  [2] Poly-1 值域 [0, eps]，且对 logits 有梯度
  [3] 软周长：预测=标注时为 0；形状变大时单调上升；有梯度
  [4] 边缘梯度对齐：方向一致 ≈ 0，方向正交显著大于 0；极性翻转（亮到暗/暗到亮）不罚
  [5] 三项都能通过 logits 反传到网络参数层面（梯度有限、非零）
"""
import torch
import torch.nn.functional as F

import sys
sys.path.insert(0, r'E:\mkl\code\python_code\carotid-artery')
from utils import (poly1_term, perimeter_match_loss, edge_gradient_align_loss,
                   _tv_perimeter)

torch.manual_seed(0)
fails = []


def check(name, cond, extra=''):
    print(('  [PASS] ' if cond else '  [FAIL] ') + name + ((' | ' + extra) if extra else ''))
    if not cond:
        fails.append(name)


def mk_label(mask):
    fg = mask.view(1, 1, *mask.shape).float()
    return torch.cat([1.0 - fg, fg], dim=1).repeat(B, 1, 1, 1)


B, H, W = 2, 64, 64
yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
mask = ((yy - 32) ** 2 + (xx - 32) ** 2 < 15 ** 2).float()
label = mk_label(mask)
logits = torch.randn(B, 2, H, W, requires_grad=True)
img = mask.unsqueeze(0).unsqueeze(0).repeat(B, 1, 1, 1) + 0.02 * torch.randn(B, 1, H, W)

print('[1] Poly-1')
v = poly1_term(logits, label, eps=0.5)
check('值域 [0, eps]', 0.0 <= float(v) <= 0.5 + 1e-6, 'value=%.5f' % float(v))
v.backward(retain_graph=True)
check('对 logits 有梯度', logits.grad is not None and float(logits.grad.abs().sum()) > 0,
      'grad_sum=%.3e' % float(logits.grad.abs().sum()))
logits.grad = None

print('[2] 软周长')
signed = (2.0 * mask.view(1, 1, H, W) - 1.0).repeat(B, 1, 1, 1)
perfect = torch.cat([-8.0 * signed, 8.0 * signed], dim=1)
v0 = perimeter_match_loss(perfect, label)
check('预测=标注时趋 0', float(v0) < 1e-3, 'v=%.6f' % float(v0))
p = torch.softmax(perfect, dim=1)[:, 1:2]
gt_per = _tv_perimeter(label[:, 1:2])
pr_per = _tv_perimeter(p)
check('软周长与标注周长同量纲',
      0.8 < float(pr_per.mean() / gt_per.mean()) < 1.5,
      'pred=%.1f gt=%.1f' % (float(pr_per.mean()), float(gt_per.mean())))
dilated = F.max_pool2d(mask.unsqueeze(0).unsqueeze(0), 5, 1, 2)
grow = torch.where(dilated > 0.5, torch.full((B, 2, H, W), 6.0), torch.zeros(B, 2, H, W))
v1 = perimeter_match_loss(grow, label)
check('形状变大时上升', float(v1) > float(v0) + 1e-4, 'grow=%.5f base=%.6f' % (float(v1), float(v0)))
logits2 = torch.randn(B, 2, H, W, requires_grad=True)
perimeter_match_loss(logits2, label).backward()
check('对 logits 有梯度', float(logits2.grad.abs().sum()) > 0,
      'grad_sum=%.3e' % float(logits2.grad.abs().sum()))

print('[3] 边缘梯度对齐')
x = torch.arange(W).float().view(1, 1, 1, W).repeat(B, 1, H, 1)
step_v = (x > 32).float()                          # 竖直阶跃（左暗右亮）
step_h = step_v.transpose(-1, -2).contiguous()     # 水平阶跃
lg_v = torch.cat([-8.0 * step_v, 8.0 * step_v], dim=1)
lg_h = torch.cat([-8.0 * step_h, 8.0 * step_h], dim=1)
v_same = edge_gradient_align_loss(lg_v, step_v)
v_orth = edge_gradient_align_loss(lg_h, step_v)
check('方向一致时显著低于正交', float(v_same) < 0.15 and float(v_orth) > float(v_same) + 0.4,
      'aligned=%.5f orth=%.5f' % (float(v_same), float(v_orth)))
check('方向正交显著更大', float(v_orth) > float(v_same) + 0.3,
      'orth=%.5f aligned=%.5f' % (float(v_orth), float(v_same)))
v_flip = edge_gradient_align_loss(lg_v, 1.0 - step_v)
check('极性翻转不罚（亮到暗与暗到亮等价）', float(v_flip) < 0.05, 'flip=%.5f' % float(v_flip))
shifted = (x > 40).float()
v_shift = edge_gradient_align_loss(lg_v, shifted)
check('边缘错位时上升', float(v_shift) > float(v_same) + 0.05,
      'shift=%.5f aligned=%.5f' % (float(v_shift), float(v_same)))
logits3 = torch.randn(B, 2, H, W, requires_grad=True)
edge_gradient_align_loss(logits3, img).backward()
check('对 logits 有梯度', float(logits3.grad.abs().sum()) > 0,
      'grad_sum=%.3e' % float(logits3.grad.abs().sum()))
val = float(edge_gradient_align_loss(logits3.detach(), img))
check('值域 [0, 2]', 0.0 <= val <= 2.0 + 1e-6, 'value=%.5f' % val)

print('[4] 三项叠加后仍有限')
l = (0.5 * poly1_term(logits3, label) + 0.3 * perimeter_match_loss(logits3, label)
     + 0.2 * edge_gradient_align_loss(logits3, img))
check('组合损失有限', torch.isfinite(l).all().item(), 'v=%.5f' % float(l))

print('\n结果：' + ('全绿（0 项失败）' if not fails else ('失败 %d 项：%s' % (len(fails), fails))))
sys.exit(1 if fails else 0)
