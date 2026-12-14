# coding=utf-8
"""cvartail 的「A0 基础项」改造冒烟（2026-11-29，CPU 可跑，不占卡）。

新增开关 `--tl_base`（ce_dice / bce_dice_sum）与 `--rhd_base` / `--bl_base` 同一套处理：
  ce_dice      → 0.5CE + 0.5Dice + 0.05·area + w·CVaR（历史 200ep 口径，必须逐位不变）
  bce_dice_sum → A0 基线（BCE + soft Dice 各 1.0）+ 0.05·area + w·CVaR

校验：
  1) 老口径逐位不变（与手工 0.5CE+0.5Dice+area+cvar 比较，torch.equal）
  2) A0 口径等于 bce_dice_sum_parts + area + cvar（torch.equal）
  3) CVaR 确实按 top-k 取点：k = round(H·W·q)，且只抬高最远那批像素时读数上升
  4) train.py 的参数校验：--tl_base 配非 cvartail 损失必须 exit 2

用法：python scripts\smoke_cvar_a0.py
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
from torch.nn.modules.loss import CrossEntropyLoss

from trainer import cvartail_seg_loss_parts, bce_dice_sum_parts
from utils import (DiceLoss, area_consistency_loss, cvar_distance_tail_loss,
                   _signed_distance)

FAIL = []


def check(name, cond, extra=''):
    print(('PASS  ' if cond else 'FAIL  ') + name + (('  ' + extra) if extra else ''))
    if not cond:
        FAIL.append(name)


def make_case(seed=0, b=2, h=64, w=64):
    torch.manual_seed(seed)
    label = torch.zeros(b, h, w, dtype=torch.long)
    label[:, 18:46, 18:46] = 1                      # 一个方块斑块
    label[1, 8:12, 50:58] = 1                       # 第二个样本另加一小块
    logits = torch.randn(b, 2, h, w) * 1.2
    logits[:, 1] += (label.float() * 3.0)           # 给前景一点正向偏置，避免全错
    return logits.requires_grad_(True), label


def manual_old(out, label, tl_w=0.1, tl_q=0.1, tl_area_w=0.05):
    ce = CrossEntropyLoss()(out, label.long())
    dice = DiceLoss(2)(out, label, softmax=True)
    cvar = cvar_distance_tail_loss(out, label, q=tl_q)
    return (0.5 * ce + 0.5 * dice
            + tl_area_w * area_consistency_loss(out, label)
            + tl_w * cvar), ce, dice, cvar


def manual_a0(out, label, tl_w=0.1, tl_q=0.1, tl_area_w=0.05):
    main, ce, dice = bce_dice_sum_parts(out, label)
    cvar = cvar_distance_tail_loss(out, label, q=tl_q)
    return main + tl_area_w * area_consistency_loss(out, label) + tl_w * cvar, ce, dice, cvar


def main():
    out, label = make_case()

    # ---- 1 老口径逐位不变
    t_old, ce_o, dice_o, cvar_o = manual_old(out, label)
    t_new, ce_n, dice_n, cvar_n = cvartail_seg_loss_parts(
        out, label, base='ce_dice', tl_w=0.1, tl_q=0.1, tl_area_w=0.05,
        ce_loss=CrossEntropyLoss(), dice_loss=DiceLoss(2))
    check('1a base=ce_dice 总损失与历史算式逐位一致', torch.equal(t_old, t_new),
          'old=%.6f new=%.6f' % (t_old.item(), t_new.item()))
    check('1b 三个分项逐位一致',
          torch.equal(ce_o, ce_n) and torch.equal(dice_o, dice_n) and torch.equal(cvar_o, cvar_n))

    # ---- 2 A0 口径
    t_ref, ce_r, dice_r, cvar_r = manual_a0(out, label)
    t_a0, ce_a, dice_a, cvar_a = cvartail_seg_loss_parts(
        out, label, base='bce_dice_sum', tl_w=0.1, tl_q=0.1, tl_area_w=0.05,
        ce_loss=CrossEntropyLoss(), dice_loss=DiceLoss(2))
    check('2a base=bce_dice_sum 与「A0 基础项 + area + CVaR」逐位一致',
          torch.equal(t_ref, t_a0), 'ref=%.6f new=%.6f' % (t_ref.item(), t_a0.item()))
    check('2b 分项一致（bce/dice/cvar）',
          torch.equal(ce_r, ce_a) and torch.equal(dice_r, dice_a) and torch.equal(cvar_r, cvar_a))
    check('2c 梯度可回传且非零', torch.isfinite(t_a0).item() and t_a0.backward() is None
          and out.grad is not None and torch.isfinite(out.grad).all().item()
          and out.grad.abs().sum().item() > 0)

    # ---- 3 top-k 语义
    h, w = 64, 64
    q = 0.1
    kmax = max(1, int(round(h * w * q)))
    # 直接复算 e = |p - gt| · clamp(D/d0, max=3) 的 top-k 均值，验证 k 的取点数
    prob = torch.softmax(out.detach(), dim=1)[:, 1]
    gt = (label > 0).float()
    dist = []
    for g in gt.numpy().astype(bool):
        phi = _signed_distance(g) * float(max(g.shape))
        dist.append(torch.from_numpy(abs(phi).astype('float32')))
    d = torch.stack(dist)
    e = torch.abs(prob - gt) * (d / 10.0).clamp(max=3.0)
    k = max(1, int(round(e.shape[1] * e.shape[2] * q)))
    vals = torch.topk(e.reshape(e.shape[0], -1), k, dim=1).values
    manual = vals.mean(dim=1).mean().item()
    got = cvar_distance_tail_loss(out.detach(), label, q=q).item()
    check('3a q=0.1 等价于逐切片 top-%d 均值' % k, abs(manual - got) < 1e-5,
          'manual=%.6f got=%.6f' % (manual, got))
    check('3b k 与 H·W·q 一致（64²·0.1 → %d）' % kmax, k == kmax)

    # 只在「离 GT 最远的背景像素」上加误报，CVaR 应上升
    out2, lab2 = make_case(seed=1)
    far = (lab2 == 0)
    out2d = out2.detach().clone()
    out2d[:, 1][..., 0, :] += 1.0      # 顶行（离中间斑块最远）抬前景分
    l_hi = cvar_distance_tail_loss(out2d, lab2, q=0.1).item()
    l_lo = cvar_distance_tail_loss(out2.detach(), lab2, q=0.1).item()
    check('3c 远处误报抬升 CVaR 读数', l_hi > l_lo, 'lo=%.6f hi=%.6f' % (l_lo, l_hi))

    # ---- 4 参数登记与校验
    py = sys.executable
    base = [py, os.path.join(ROOT, 'train.py'), '--dataset', 'Carotid',
            '--max_epochs', '1', '--batch_size', '1']
    bad = base + ['--loss', 'rhd', '--tl_base', 'bce_dice_sum']
    r1 = subprocess.run(bad, cwd=ROOT, capture_output=True, text=True)
    check('4a --loss rhd + --tl_base 被拦（exit 2）', r1.returncode == 2,
          'rc=%d' % r1.returncode)
    r2 = subprocess.run([py, os.path.join(ROOT, 'train.py'), '--help'],
                        cwd=ROOT, capture_output=True, text=True)
    check('4b --tl_base 已登记进 argparse（help 可见，choices 含 bce_dice_sum）',
          r2.returncode == 0 and '--tl_base' in r2.stdout and 'bce_dice_sum' in r2.stdout,
          'rc=%d' % r2.returncode)

    print('')
    if FAIL:
        print('SMOKE FAIL: %d 项' % len(FAIL))
        for f in FAIL:
            print('  - ' + f)
        return 1
    print('SMOKE PASS: 全部通过')
    return 0


if __name__ == '__main__':
    sys.exit(main())
