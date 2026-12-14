# coding=utf-8
"""rhdcvar（RHD × CVaR 按距离轴分工）冒烟（2026-11-29，CPU 可跑，不占卡）。

设计：0~I 像素由 RHD tail 剖面负责（d+ 在 I 处截断），>I 像素由 CVaR 负责
（距离整体减 I 后 clamp 到 0）。校验：
  1) cvar 的 d_offset=0 与历史实现逐位一致（手工 top-k 复算）
  2) d_offset=I 时，只存在「窗口内」误差（预测比 GT 缩 2 px）→ 窗口外项恰为 0
  3) 同一预测缩 20 px（误差越过 I=16）→ 窗口外项 > 0
  4) 总量 = A0 基础项 + w_in·RHD(tail,p1,I16) + w_far·CVaR_far（逐位一致）
  5) 参数校验：--hyb_w_far 配非 rhdcvar 损失被拦 exit 2；--loss rhdcvar 已登记

用法：python scripts\smoke_rhdcvar.py
"""
import os
import subprocess
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import numpy as np
import torch
from torch.nn.modules.loss import CrossEntropyLoss

from trainer import bce_dice_sum_parts
from utils import (DiceLoss, _signed_distance, cvar_distance_tail_loss,
                   regional_hd_loss)

FAIL = []


def check(name, cond, extra=''):
    print(('PASS  ' if cond else 'FAIL  ') + name + (('  ' + extra) if extra else ''))
    if not cond:
        FAIL.append(name)


def square_case(h=96, w=96, shrink=0, seed=0, sharp=8):
    """GT = 中间方块 [28:68, 28:68]；预测 = 该方块向内缩 shrink 像素。"""
    torch.manual_seed(seed)
    gt = torch.zeros(h, w)
    gt[28:68, 28:68] = 1.0
    pred = gt.clone()
    if shrink > 0:
        pred[:] = 0.0
        pred[28 + shrink:68 - shrink, 28 + shrink:68 - shrink] = 1.0
    logits = torch.full((1, 2, h, w), 0.0)
    logits[0, 1] = float(sharp) * (2.0 * pred - 1.0)      # 近硬标签，|p-gt|≈1
    label = gt.long().unsqueeze(0)
    return logits, label


def main():
    H = W = 96
    I = 16
    q = 0.02

    # ---- 1 d_offset=0 与历史一致（手工复算 top-k）
    logits, label = square_case(shrink=6)
    g = (label[0] > 0).numpy().astype(bool)
    phi = np.abs(_signed_distance(g) * float(max(g.shape))).astype('float32')
    d = torch.from_numpy(phi)
    p = torch.softmax(logits, 1)[0, 1]
    e = torch.abs(p - (label[0] > 0).float()) * (d / 10.0).clamp(max=3.0)
    k = max(1, int(round(H * W * q)))
    manual = torch.topk(e.reshape(-1), k).values.mean().item()
    got0 = cvar_distance_tail_loss(logits, label, q=q, d_offset=0.0).item()
    check('1 d_offset=0 与历史 top-k 复算逐位一致', abs(manual - got0) < 1e-6,
          'manual=%.6f got=%.6f k=%d' % (manual, got0, k))

    # ---- 2 窗口内误差 → 窗口外项为 0
    # 用 ±25 的近硬标签：±8 时背景像素残留 p≈1e-4，乘 3 倍距离权重后仍有 1e-3 级信号
    logits2, label2 = square_case(shrink=2, sharp=25)
    far2 = cvar_distance_tail_loss(logits2, label2, q=q, d_offset=float(I)).item()
    check('2 仅窗口内误差（缩 2 px < I=%d）时窗口外项恰为 0' % I, far2 < 1e-6,
          'l_far=%.3e' % far2)

    # ---- 3 越界误差 → 窗口外项 > 0
    logits3, label3 = square_case(shrink=20, sharp=25)
    far3 = cvar_distance_tail_loss(logits3, label3, q=q, d_offset=float(I)).item()
    within3 = cvar_distance_tail_loss(logits3, label3, q=q, d_offset=0.0).item()
    check('3 缩 20 px（误差越过 I）时窗口外项 > 0，且小于未偏移版', far3 > 0 and far3 < within3,
          'far=%.6f full=%.6f' % (far3, within3))

    # ---- 4 总式逐位一致（调用 trainer 里的同一函数）
    from trainer import rhdcvar_seg_loss_parts
    w_in, w_far = 0.41, 0.10
    l_main, l_ce, l_dice = bce_dice_sum_parts(logits3, label3)
    l_in = regional_hd_loss(logits3, label3, term='sym', iters=I, profile='tail', p=1.0)
    l_far = cvar_distance_tail_loss(logits3, label3, q=q, d_offset=float(I))
    total_ref = l_main + w_in * l_in + w_far * l_far
    total_new, _, _, in_new, far_new = rhdcvar_seg_loss_parts(
        logits3, label3, w_in=w_in, w_far=w_far, iters=I, p=1.0, q=q)
    check('4 总式 = A0 基础项 + w_in·RHD_in + w_far·CVaR_far（逐位一致）',
          torch.equal(total_ref, total_new)
          and torch.equal(l_in, in_new) and torch.equal(l_far, far_new),
          'total=%.6f  main=%.6f  in=%.6f  far=%.6f'
          % (total_ref.item(), l_main.item(), l_in.item(), l_far.item()))

    # ---- 4b 反向：两项各自可导、梯度有限
    for nm, term in (('RHD_in', w_in * l_in), ('CVaR_far', w_far * l_far)):
        lg = logits3.clone().requires_grad_(True)
        if nm == 'CVaR_far':
            v = cvar_distance_tail_loss(lg, label3, q=q, d_offset=float(I)) * w_far
        else:
            v = regional_hd_loss(lg, label3, term='sym', iters=I, profile='tail', p=1.0) * w_in
        v.backward()
        check('4b %s 梯度有限且非零' % nm,
              torch.isfinite(lg.grad).all().item() and lg.grad.abs().sum().item() > 0)

    # ---- 5 参数校验与登记
    py = sys.executable
    r1 = subprocess.run([py, os.path.join(ROOT, 'train.py'), '--dataset', 'Carotid',
                         '--loss', 'ce_dice', '--hyb_w_far', '0.2'],
                        cwd=ROOT, capture_output=True, text=True)
    check('5a --hyb_w_far 配非 rhdcvar 损失被拦（exit 2）', r1.returncode == 2,
          'rc=%d' % r1.returncode)
    r2 = subprocess.run([py, os.path.join(ROOT, 'train.py'), '--help'],
                        cwd=ROOT, capture_output=True, text=True)
    check('5b --loss 已含 rhdcvar、--hyb_* 已登记',
          'rhdcvar' in r2.stdout and '--hyb_w_in' in r2.stdout and '--hyb_q' in r2.stdout)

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
