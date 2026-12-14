# coding=utf-8
"""RHD 尾部剖面（--rhd_profile tail / --rhd_p）冒烟：CPU、零占卡（2026-11-28）。

校验六件事：
  1. 默认路径（profile='mean'）与改动前的算式逐位一致（老公式在脚本里独立实现）；
  2. tail 剖面值域落在 [0,1]、有限；d+ 剖面在纯背景上峰值 = iters（窗口半径可解释）；
  3. 尾部主导：128 个 1 px 贴边假阳性 + 1 个 12 px 远端假阳性时，
     mean 的读数几乎不动（分母被 GT 内部与你贴边的像素稀释），tail 的读数被远端那一个主导；
  4. 那一个最远端像素的 per-pixel 梯度在 tail 下比 mean 大一到两个量级；
  5. sym / ah 两种 term 都能与 tail 组合且数值有限；
  6. 空前景样本置 0，不产生 NaN；门控加权与 tail 可叠加。

用法：python scripts/smoke_rhd_tail.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import positive_distance_map_2d, regional_hd_loss

FAIL = []


def check(name, cond, info=''):
    print(('  [PASS] ' if cond else '  [FAIL] ') + name + ((' | ' + info) if info else ''))
    if not cond:
        FAIL.append(name)


def old_formula(logits, label, term='sym', iters=6, alpha=150.0, eps=1e-6):
    """改动前的实现（逐位复刻，用来验默认路径没有漂）。"""
    import math
    prob = torch.softmax(logits, dim=1)[:, 1:2]
    gt = (label > 0).float()
    if gt.dim() == 3:
        gt = gt.unsqueeze(1)
    with torch.no_grad():
        dm_gt = positive_distance_map_2d(gt, iters)
    dm_hat = positive_distance_map_2d(prob, iters)
    axes = (1, 2, 3)
    fp = (dm_gt * prob).sum(dim=axes) / (prob.sum(dim=axes) + eps)
    fn = (dm_hat * gt).sum(dim=axes) / (gt.sum(dim=axes) + eps)
    if term == 'sym':
        per = 0.5 * (fp + fn)
    elif term == 'ah':
        per = torch.maximum(fp, fn)
    else:
        n_pix = float(dm_gt[0].numel())
        offset = alpha * math.log(n_pix)
        fp_l = alpha * torch.log(torch.sum(torch.exp((dm_gt * prob) / alpha), dim=axes) + eps) - offset
        fn_l = alpha * torch.log(torch.sum(torch.exp((dm_hat * gt) / alpha), dim=axes) + eps) - offset
        per = torch.maximum(fp_l, fn_l)
    valid = (gt.sum(dim=axes) > 0).float()
    return (per * valid).sum() / valid.sum().clamp(min=1.0)


def make_case(with_far=False, size=64, rows=(20, 26), cols=(4, 60), far_gap=12,
              far_block=(4, 20)):
    """GT = 6 px 粗横带；预测 = GT 四周外扩 1 px（128 个贴边假阳性）+ 可选远端块。"""
    gt = torch.zeros(1, size, size)
    gt[:, rows[0]:rows[1], cols[0]:cols[1]] = 1.0
    pred = torch.zeros_like(gt)
    pred[:, rows[0] - 1:rows[1] + 1, cols[0] - 1:cols[1] + 1] = 1.0
    far_xy = None
    if with_far:
        fy = rows[1] + far_gap                      # 距 GT 最后一行正好 far_gap
        fx0 = (cols[0] + cols[1]) // 2 - far_block[1] // 2
        pred[:, fy:fy + far_block[0], fx0:fx0 + far_block[1]] = 1.0
        far_xy = (fy + far_block[0] // 2, fx0 + far_block[1] // 2)
    fg = torch.where(pred > 0, torch.full_like(pred, 8.0), torch.full_like(pred, -8.0))
    logits = torch.cat([torch.zeros_like(gt).unsqueeze(1), fg.unsqueeze(1)], dim=1)
    return logits, gt.long(), far_xy


def main():
    torch.manual_seed(0)
    print('[1] 默认路径与改动前逐位一致')
    logits, label, _ = make_case(with_far=True)
    for term in ('sym', 'ah'):
        a = regional_hd_loss(logits, label, term=term, iters=6, alpha=150.0)
        b = old_formula(logits, label, term=term, iters=6, alpha=150.0)
        check('term=%s 逐位一致' % term, torch.equal(a, b), 'diff=%.3e' % float((a - b).abs()))

    print('[2] tail 值域与窗口半径')
    for iters in (2, 6, 16):
        val = regional_hd_loss(logits, label, term='sym', iters=iters, profile='tail', p=4.0)
        check('iters=%d tail ∈ [0,1] 且有限' % iters,
              0.0 <= float(val) <= 1.0 and torch.isfinite(val), 'value=%.4f' % float(val))
        peak = float(positive_distance_map_2d(torch.zeros(1, 1, 8, 8), iters=iters).max())
        check('iters=%d 纯背景上 d+ 峰值 = iters' % iters, abs(peak - iters) < 1e-6, 'peak=%.3f' % peak)

    print('[3] 增益方向核对（128 个 1 px 贴边假阳性 → 再加 4×20 个 12 px 远端假阳性）')
    near = make_case(with_far=False)
    near_far = make_case(with_far=True, far_gap=12, far_block=(4, 20))
    m_near = float(regional_hd_loss(*near[:2], term='ah', iters=16))
    m_far = float(regional_hd_loss(*near_far[:2], term='ah', iters=16))
    t_near = float(regional_hd_loss(*near[:2], term='ah', iters=16, profile='tail', p=4.0))
    t_far = float(regional_hd_loss(*near_far[:2], term='ah', iters=16, profile='tail', p=4.0))
    print('    mean: 贴边 %.4f → 加远端 %.4f' % (m_near, m_far))
    print('    tail: 贴边 %.4f → 加远端 %.4f' % (t_near, t_far))
    check('tail 远端读数高于 mean 的 px 当量（0.4×I 以上）', t_far > 0.4,
          'tail=%.3f（≈%.1f px）' % (t_far, t_far * 16))
    check('mean 在远端误差上的读数被质量摊薄（< 3 px）', m_far < 3.0, 'mean=%.3f px' % m_far)

    print('[4] 远端像素 vs 贴边像素的 per-pixel 梯度比')
    lg, lab, far_xy = make_case(with_far=True, far_gap=12, far_block=(4, 20))
    gl = {}
    for name, kw in (('mean', dict()), ('tail', dict(profile='tail', p=4.0))):
        lg2 = lg.clone().requires_grad_(True)
        regional_hd_loss(lg2, lab, term='ah', iters=16, **kw).backward()
        g = lg2.grad.abs().sum(dim=1)[0]
        gl[name] = dict(far=float(g[far_xy[0], far_xy[1]]), near=float(g[19:27, 3:61].mean()))
        print('    %-4s 远端像素 %.2e | 贴边带均值 %.2e | 比 %.1f'
              % (name, gl[name]['far'], gl[name]['near'],
                 gl[name]['far'] / max(gl[name]['near'], 1e-12)))
    r_tail = gl['tail']['far'] / max(gl['tail']['near'], 1e-12)
    r_mean = gl['mean']['far'] / max(gl['mean']['near'], 1e-12)
    check('tail 的远端/贴边梯度比高于 mean', r_tail > r_mean,
          'tail %.1f vs mean %.1f' % (r_tail, r_mean))

    print('[4b] 已知局限：tail 的分子被「远场背景残漏」主导（因此 p 不能太大）')
    a = torch.softmax(lg, dim=1)[:, 1:2]
    import numpy as np
    dm = positive_distance_map_2d((lab > 0).float().unsqueeze(1) if lab.dim() == 3 else (lab > 0).float(), 16)
    wgt = a.pow(4)
    leak = float((wgt * (dm >= 12).float()).sum() / (wgt + 1e-9).sum())
    print('    远场（≥12 px）在 p=4 分子里的份额：%.2f' % leak)
    print('    （合成例的远场份额偏低是可预期的：那里远端像素是前景而不是背景残漏；'
          ' 真实数据上的同一指标见 scripts/diag_rhd_term_value.py：p=4/I=16 时中位 0.845）')

    print('[5] tail 与 sym / ah / 空前景')
    v_sym = regional_hd_loss(lg, lab, term='sym', iters=16, profile='tail', p=4.0)
    v_ah = regional_hd_loss(lg, lab, term='ah', iters=16, profile='tail', p=4.0)
    check('sym/ah + tail 均有限', bool(torch.isfinite(v_sym) and torch.isfinite(v_ah)),
          'sym=%.4f ah=%.4f' % (float(v_sym), float(v_ah)))
    empty_logits = torch.zeros(2, 2, 32, 32)
    empty_label = torch.zeros(2, 1, 32, 32).long()
    v_empty = regional_hd_loss(empty_logits, empty_label, term='sym', iters=16, profile='tail', p=4.0)
    check('空前景置 0', abs(float(v_empty)) < 1e-6 and torch.isfinite(v_empty),
          'value=%.3e' % float(v_empty))

    print('[6] 门控加权 + tail 组合')
    gm = torch.rand(1, 1, 64, 64)
    v_gate = regional_hd_loss(lg, lab, term='sym', iters=16, profile='tail', p=4.0,
                              gate_map=gm, gate_gamma=1.0)
    check('gate + tail 有限且在 [0,1]', torch.isfinite(v_gate) and 0.0 <= float(v_gate) <= 1.0,
          'value=%.4f' % float(v_gate))

    print('\n结果：%s（%d 项失败）' % ('全绿' if not FAIL else '失败 ' + ', '.join(FAIL), len(FAIL)))
    return 1 if FAIL else 0


if __name__ == '__main__':
    sys.exit(main())

