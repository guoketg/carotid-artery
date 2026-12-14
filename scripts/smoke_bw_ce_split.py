# coding=utf-8
"""边界带加权 CE（`--loss bw_ce_dice` / `--rhd_base bw_ce_dice`）冒烟（2026-12-01，CPU，不占卡）。

背景：split 的损失验证需要「A0 基础项 + 只对 GT 边界带的 CE 加权」这一单变量，
以及它和区域 HD 项（RHD sym）的同叠。原有 `--domain_loss` 是
0.5ce_bw + 0.5dice + clDice + area + far 的整包，不能当单变量；故新增基础项口径
`bw_ce_dice`：CE 权重 = 1 + λ·band（band 由 GT 膨胀−腐蚀差加宽 ±radius 像素），
Dice 与 A0 相同，两项各 1.0。

校验：
  1) λ=0 时逐像素加权 CE 与普通 CE 逐位相等（权重恒为 1，不能有额外缩放）
  2) λ>0 时同一批错误预测的读数确实变大（权重落在 GT 边界带）
  3) bw_ce_dice_parts 的总式 = ce 分项 + dice 分项，且分项有限
  4) 对 logits 反传后梯度有限且非零（不是常数项）
  5) RHD 同叠式：w=0 时与纯基础项逐位相等，w>0 时增大；梯度有限
  6) train.py 参数校验：`--cbw_lambda` 配非 bw 损失必须 exit 2

用法：python scripts\smoke_bw_ce_split.py
"""
import os
import subprocess
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import torch
import torch.nn.functional as F

from trainer import bw_ce_dice_parts
from utils import DiceLoss, BoundaryWeightedCELoss, regional_hd_loss

FAIL = []


def check(name, cond, extra=''):
    print(('PASS  ' if cond else 'FAIL  ') + name + (('  ' + extra) if extra else ''))
    if not cond:
        FAIL.append(name)


def make_case(seed=0, b=2, h=64, w=64):
    torch.manual_seed(seed)
    label = torch.zeros(b, h, w, dtype=torch.long)
    label[:, 16:48, 18:46] = 1
    label[1, 6:11, 50:58] = 1
    logits = torch.randn(b, 2, h, w) * 1.2
    logits[:, 1] += (label.float() * 3.0)
    return logits.requires_grad_(True), label


def main():
    logits, label = make_case()
    dice = DiceLoss(2)

    ce_plain = F.cross_entropy(logits, label.long())
    ce_bw0 = BoundaryWeightedCELoss(lam=0.0, radius=2)(logits, label)
    check('C1 λ=0 等于普通 CE', torch.allclose(ce_plain, ce_bw0, atol=1e-6),
          'plain=%.6f bw0=%.6f' % (ce_plain.item(), ce_bw0.item()))

    ce_bw3 = BoundaryWeightedCELoss(lam=3.0, radius=2)(logits, label)
    check('C2 λ=3 读数大于 λ=0', ce_bw3.item() > ce_bw0.item() + 1e-4,
          'bw3=%.6f bw0=%.6f' % (ce_bw3.item(), ce_bw0.item()))

    total, l_ce, l_dice = bw_ce_dice_parts(logits, label, BoundaryWeightedCELoss(3.0, 2), dice)
    check('C3 总式 = ce + dice 分项', torch.allclose(total, l_ce + l_dice, atol=1e-6),
          'total=%.6f' % total.item())
    check('C4 分项有限', bool(torch.isfinite(total) and torch.isfinite(l_ce) and torch.isfinite(l_dice)))

    total.backward()
    g = logits.grad
    check('C5 梯度有限且非零', bool(g is not None and torch.isfinite(g).all()
                                    and g.abs().sum().item() > 0),
          'grad_sum=%.4f' % (g.abs().sum().item() if g is not None else float('nan')))

    # RHD 同叠：w=0 必须与纯基础项逐位相等（单变量），w>0 时增大
    logits2, label2 = make_case(seed=1)
    base = bw_ce_dice_parts(logits2, label2, BoundaryWeightedCELoss(3.0, 2), dice)[0]
    rhd = regional_hd_loss(logits2, label2, term='sym', iters=2, alpha=150.0)
    total0 = base + 0.0 * rhd
    total5 = base + 0.5 * rhd
    check('C6 rhd_w=0 与基础项逐位相等', torch.equal(total0, base))
    check('C7 rhd 项非负且可加', rhd.item() >= 0 and total5.item() >= total0.item() - 1e-6,
          'rhd=%.6f' % rhd.item())

    total5.backward()
    g2 = logits2.grad
    check('C8 组合式梯度有限', bool(g2 is not None and torch.isfinite(g2).all()))

    # 参数校验：非 bw 损失给 --cbw_lambda 必须被 parser.error 拦下（exit 2）
    py = sys.executable
    cmd = [py, os.path.join(ROOT, 'train.py'), '--arch', 'unet', '--subset', 'SPARC',
           '--list_dir', './lists/lists_official', '--loss', 'ce_dice', '--cbw_lambda', '5']
    r = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    check('C9 非法 --cbw_lambda 组合 exit=2', r.returncode == 2, 'exit=%d' % r.returncode)

    print('')
    if FAIL:
        print('FAILED: %d 项 —— %s' % (len(FAIL), '; '.join(FAIL)))
        return 1
    print('ALL PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
