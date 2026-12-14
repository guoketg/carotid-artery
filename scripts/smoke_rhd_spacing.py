"""AADL 冒烟：间距感知 RHD top-k 的数值与梯度检查（CPU，不占 GPU）。"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import _rhd_topk, regional_hd_loss  # noqa: E402


def make_case(shift_row=0, shift_col=0):
    gt = torch.zeros(1, 1, 64, 64)
    gt[0, 0, 32, 16:48] = 1.0
    pred = torch.zeros_like(gt)
    pred[0, 0, 32 + shift_row, 16 + shift_col:48 + shift_col] = 1.0
    prob = torch.where(pred > 0.5, torch.tensor(0.9), torch.tensor(0.1))
    return gt, prob


def main():
    ok = True

    # 1) 纵向错位：间距 0.665 应比像素口径小
    gt, prob = make_case(shift_row=8)
    p = prob.clone().requires_grad_(True)
    l_pix = _rhd_topk(p, gt, k=64, tau=0.5, scale=16.0, spacing_yx=1.0)
    l_aniso = _rhd_topk(p, gt, k=64, tau=0.5, scale=16.0, spacing_yx=0.665)
    print(f"[1] vertical shift: pixel={l_pix.item():.6f} aniso={l_aniso.item():.6f}")
    if not (l_aniso < l_pix):
        print("  FAIL: aniso should be smaller for vertical error")
        ok = False

    # 2) 横向错位：间距不应改变（x 方向 sampling 仍为 1.0）
    gt, prob = make_case(shift_col=8)
    p = prob.clone().requires_grad_(True)
    l_pix = _rhd_topk(p, gt, k=64, tau=0.5, scale=16.0, spacing_yx=1.0)
    l_aniso = _rhd_topk(p, gt, k=64, tau=0.5, scale=16.0, spacing_yx=0.665)
    print(f"[2] horizontal shift: pixel={l_pix.item():.6f} aniso={l_aniso.item():.6f}")
    if abs(l_pix.item() - l_aniso.item()) > 1e-6:
        print("  FAIL: horizontal error should be unchanged by sy spacing")
        ok = False

    # 3) 梯度有限且非零
    gt, prob = make_case(shift_row=8)
    p = prob.clone().requires_grad_(True)
    loss = _rhd_topk(p, gt, k=64, tau=0.5, scale=16.0, spacing_yx=0.665)
    loss.backward()
    g = p.grad
    print(f"[3] grad finite={torch.isfinite(g).all().item()} "
          f"abs_sum={g.abs().sum().item():.6e} nonzero={(g.abs().sum() > 0).item()}")
    if not (torch.isfinite(g).all().item() and g.abs().sum().item() > 0):
        print("  FAIL: gradient not finite/nonzero")
        ok = False

    # 4) 空 GT 应为 0
    gt0 = torch.zeros(1, 1, 64, 64)
    _, prob = make_case(shift_row=8)
    l0 = _rhd_topk(prob, gt0, k=64, tau=0.5, scale=16.0, spacing_yx=0.665)
    print(f"[4] empty GT loss={l0.item():.6e}")
    if abs(l0.item()) > 1e-8:
        print("  FAIL: empty GT should be zero")
        ok = False

    # 5) regional_hd_loss 入口：spacing 生效且数值有限
    gt, prob = make_case(shift_row=8)
    logits = torch.zeros(1, 2, 64, 64)
    logits[:, 1] = torch.logit(prob[:, 0])
    l1 = regional_hd_loss(logits, gt.long(), profile='topk', topk=64,
                          topk_scale=16.0, spacing_yx=1.0)
    l2 = regional_hd_loss(logits, gt.long(), profile='topk', topk=64,
                          topk_scale=16.0, spacing_yx=0.665)
    print(f"[5] regional_hd_loss: pixel={l1.item():.6f} aniso={l2.item():.6f}")
    if not (torch.isfinite(l1).item() and torch.isfinite(l2).item() and l2 < l1):
        print("  FAIL: regional_hd_loss spacing path")
        ok = False

    print("ALL PASS" if ok else "HAS FAILURE")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
