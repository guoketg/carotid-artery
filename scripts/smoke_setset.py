"""非 OT 点集距离冒烟：Chamfer / CPD 的数值、梯度与方向性（CPU，不占 GPU）。"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import boundary_chamfer_loss, boundary_cpd_loss  # noqa: E402


def make_case(shift=0, size=224):
    yy, xx = torch.meshgrid(
        torch.arange(size, dtype=torch.float32),
        torch.arange(size, dtype=torch.float32), indexing='ij')
    gt = (((yy - 112.0) / 55.0) ** 2 + ((xx - 112.0) / 45.0) ** 2 <= 1.0).float()
    pred = (((yy - 112.0 - shift) / 55.0) ** 2
            + ((xx - 112.0) / 45.0) ** 2 <= 1.0).float()
    logits = torch.zeros(1, 2, size, size)
    logits[0, 1] = torch.logit(pred.clamp(0.02, 0.98))
    return logits, gt.unsqueeze(0).unsqueeze(0)


def main_loss(logits, gt):
    ce = F.binary_cross_entropy_with_logits(logits[:, 1:2], gt)
    p = torch.sigmoid(logits[:, 1:2])
    dice = 1.0 - (2.0 * (p * gt).sum() + 1.0) / (p.sum() + gt.sum() + 1.0)
    return ce + dice


def grad_norm(loss, x):
    g, = torch.autograd.grad(loss, x, retain_graph=False)
    return g.norm().item()


def main():
    ok = True
    sy = 0.665

    for name, fn in [
        ('chamfer-sum', lambda o, l: boundary_chamfer_loss(o, l, spacing_yx=sy, mode='sum')),
        ('cpd-sym', lambda o, l: boundary_cpd_loss(o, l, spacing_yx=sy, sigma=0.05, mode='sym')),
    ]:
        vals = []
        for shift in (4, 20):
            logits, gt = make_case(shift)
            logits.requires_grad_(True)
            loss = fn(logits, gt)
            g = grad_norm(loss, logits)
            vals.append(loss.item())
            print(f'[{name}] shift={shift}: loss={loss.item():.6f} grad_norm={g:.4e} '
                  f'finite={torch.isfinite(loss).item()}')
            if not (torch.isfinite(loss).item() and g > 0):
                print('  FAIL: loss/grad invalid')
                ok = False
        if not (vals[0] < vals[1]):
            print(f'  FAIL: loss should increase with shift ({vals[0]:.6f} !< {vals[1]:.6f})')
            ok = False

    # 空 GT 应为 0
    logits, _ = make_case(4)
    gt0 = torch.zeros(1, 1, 224, 224)
    for name, fn in [
        ('chamfer', lambda o, l: boundary_chamfer_loss(o, l, spacing_yx=sy)),
        ('cpd', lambda o, l: boundary_cpd_loss(o, l, spacing_yx=sy)),
    ]:
        v = fn(logits, gt0).item()
        print(f'[empty-gt] {name}: {v:.6e}')
        if abs(v) > 1e-8:
            print('  FAIL: empty GT should be zero')
            ok = False

    # 权重标定：让附加项梯度约为主损失的 10–15%
    logits, gt = make_case(8)
    logits.requires_grad_(True)
    lm = main_loss(logits, gt)
    gm = grad_norm(lm, logits)
    for name, fn, target in [
        ('chamfer-sum', lambda o, l: boundary_chamfer_loss(o, l, spacing_yx=sy, mode='sum'), 0.10),
        ('cpd-sym', lambda o, l: boundary_cpd_loss(o, l, spacing_yx=sy, sigma=0.05, mode='sym'), 0.10),
    ]:
        lg = fn(logits, gt)
        gg = grad_norm(lg, logits)
        print(f'[calib] {name}: main_grad={gm:.4e} aux_grad={gg:.4e} '
              f'suggest_w={target * gm / max(gg, 1e-12):.4g}')
        lm = main_loss(logits, gt)
        gm = grad_norm(lm, logits)

    print('ALL PASS' if ok else 'HAS FAILURE')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
