# coding=utf-8
"""RHD 项在真实样本上的读数诊断（2026-11-28）：用已落盘权重，逐例算 mean / tail 两种剖面。

回答一个问题：tail 剖面在真实数据上读数是多少、是否被「远处背景残漏」饱和。
若 fp/fn 在绝大多数例上贴着 1.0，说明该项测的是背景泄漏而不是分割误差，
再调 p / I 都不会有区分力（这条判断比在卡上跑 6 臂便宜得多）。
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval_cross_center_a0 import LIST_DIR, ROOT_PATH, _as_state, build_model
from utils import positive_distance_map_2d, regional_hd_loss


def side_values(logits, label, iters, p):
    """返回 (fp_mean, fn_mean, fp_tail, fn_tail) 的逐样本向量，以及远场泄漏占比。"""
    prob = torch.softmax(logits, dim=1)[:, 1:2]
    gt = (label > 0).float()
    if gt.dim() == 3:
        gt = gt.unsqueeze(1)
    with torch.no_grad():
        dm_gt = positive_distance_map_2d(gt, iters)
    dm_hat = positive_distance_map_2d(prob, iters)
    ax = (1, 2, 3)
    fp_m = (dm_gt * prob).sum(ax) / (prob.sum(ax) + 1e-6)
    fn_m = (dm_hat * gt).sum(ax) / (gt.sum(ax) + 1e-6)
    r_gt = (dm_gt / iters).clamp(0, 1)
    r_hat = (dm_hat / iters).clamp(0, 1)
    m_gt = (r_gt > 0).float()
    m_hat = (r_hat > 0).float()
    fp_t = ((r_gt.pow(p) * prob).sum(ax) / ((m_gt * prob).sum(ax) + 1e-6)).clamp(min=0).pow(1.0 / p)
    fn_t = ((r_hat.pow(p) * gt).sum(ax) / ((m_hat * gt).sum(ax) + 1e-6)).clamp(min=0).pow(1.0 / p)
    # 远场泄漏：距离 ≥ 0.75I 的像素贡献了 fp 分子的多少份额
    num = (r_gt.pow(p) * prob).sum(ax) + 1e-9
    far = (r_gt.pow(p) * prob * (r_gt >= 0.75).float()).sum(ax)
    leak = far / num
    return dict(fp_mean=fp_m, fn_mean=fn_m, fp_tail=fp_t, fn_tail=fn_t, leak=leak)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tag', default='')
    ap.add_argument('--arch', default='baseline')
    ap.add_argument('--vit_layers', type=int, default=0)
    ap.add_argument('--unet_style', default='plain')
    ap.add_argument('--unet_base', type=int, default=64)
    ap.add_argument('--img_size', type=int, default=224)
    ap.add_argument('--test_subset', default='Zhongnan')
    ap.add_argument('--iters', type=int, default=16)
    ap.add_argument('--p', type=float, default=4.0)
    args = ap.parse_args()
    for k in ('ddbe', 'bdfr_v2', 'bdfr_nolf', 'ddbe_nolf', 'dec_wrmm', 'dec_wrmm_mlkm',
              'dec_wrmm_nolf', 'fgr', 'couple', 'bn_adapt'):
        setattr(args, k, int(getattr(args, k, 0)) if hasattr(args, k) else 0)
    args.ddbe_hf_op = getattr(args, 'ddbe_hf_op', 'haar')
    args.bdfr_wave_op = getattr(args, 'bdfr_wave_op', 'haar')
    args.dec_wrmm_op = getattr(args, 'dec_wrmm_op', 'haar')
    args.fgr_mode = getattr(args, 'fgr_mode', 'whole')
    args.fgr_pos = getattr(args, 'fgr_pos', 'dec')
    args.a0_prep = getattr(args, 'a0_prep', 1)
    args.img_size = 224
    args.train_subset = args.test_subset

    ckpt = os.path.join(args.ckpt, 'best_model.pth') if os.path.isdir(args.ckpt) else args.ckpt
    net = build_model(args).cuda()
    net.load_state_dict(_as_state(ckpt))
    net.eval()

    from datasets.dataset_carotid import CarotidDataset
    ds = CarotidDataset(root=ROOT_PATH, list_file=os.path.join(LIST_DIR, args.test_subset, 'test.txt'),
                        split='test', img_size=224, use_wavelet=False, a0_proto=True)
    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)
    acc = {}
    with torch.no_grad():
        for b in loader:
            out = net(b['image'].cuda())
            logits = out['out'] if isinstance(out, dict) else (out[0] if isinstance(out, (tuple, list)) else out)
            v = side_values(logits, b['label'].cuda(), args.iters, args.p)
            for k, t in v.items():
                acc.setdefault(k, []).append(t.cpu().numpy())

    def rep(name):
        a = np.concatenate(acc[name])
        print('  %-9s mean %.3f | p10 %.3f | p50 %.3f | p90 %.3f | max %.3f'
              % (name, a.mean(), np.percentile(a, 10), np.percentile(a, 50),
                 np.percentile(a, 90), a.max()))
        return a

    print('[rhd-term] %s | %s | I=%d p=%.1f | n=%d' % (args.tag, args.test_subset, args.iters, args.p,
                                                      len(acc['fp_mean'])))
    a_fpm = rep('fp_mean'); a_fnmm = rep('fn_mean'); a_fpt = rep('fp_tail'); a_fnt = rep('fn_tail')
    a_leak = rep('leak')
    print('[rhd-term] tail 饱和比例（>0.9）：fp %.0f%% | fn %.0f%%'
          % (100 * (a_fpt > 0.9).mean(), 100 * (a_fnt > 0.9).mean()))
    print('[rhd-term] mean 区间：fp [%.3f, %.3f] | fn [%.3f, %.3f]'
          % (a_fpm.min(), a_fpm.max(), a_fnmm.min(), a_fnmm.max()))


if __name__ == '__main__':
    main()

