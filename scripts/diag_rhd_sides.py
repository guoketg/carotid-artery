# coding=utf-8
"""RHD 诊断（2026-11-28）：离线量「HD 的最坏点落在哪一侧、离窗口多远」。

动机：RHD 的 d+ 剖面是 I 次 3×3 软腐蚀连乘再累加，二值输入下等于棋盘距离且在 I 处截断。
若 R50 的最坏误差（决定 HD 的那一处）普遍落在 I px 之外，则该处只拿到常量惩罚，
调 w 或换 term 都不会有响应。本脚本用已落盘的 a0 权重逐例量：
    extra 侧：pred=1 且 gt=0 的像素到最近 gt 的欧氏距离 → max / mean / 超窗占比
    miss  侧：gt=1 且 pred=0 的像素到最近 pred 的欧氏距离 → max / mean / 超窗占比
并给出「哪一侧更大」的逐例计数，以及 max 与 max(extra, miss) 的比值（HD 的代理）。

用法（GPU 空闲时，一张图 ~0.03 s，160/191 例约 5-10 s）：
  python scripts/diag_rhd_sides.py --ckpt <a0 快照目录> --arch baseline --vit_layers 0 \
      --train_subset SPARC --test_subset Zhongnan --tag R50-ZN
"""
import argparse
import json
import os

import numpy as np
import torch
from scipy import ndimage as ndi
from torch.utils.data import DataLoader

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval_cross_center_a0 import LIST_DIR, ROOT_PATH, _as_state, build_model

PX_WINDOWS = (2, 6, 12, 20)


def side_stats(pred, gt):
    """返回 extra / miss 两侧的距离统计（像素单位，224 网格）。"""
    out = {}
    for name, a, b in (('extra', pred, gt), ('miss', gt, pred)):
        sel = (a > 0) & (b == 0)
        if not sel.any() or not (b > 0).any():
            out[name] = dict(n=int(sel.sum()), max=np.nan, mean=np.nan,
                             over={k: np.nan for k in PX_WINDOWS})
            continue
        d = ndi.distance_transform_edt(~(b > 0))[sel]        # 到另一侧前景的欧氏距离
        out[name] = dict(n=int(sel.sum()), max=float(d.max()), mean=float(d.mean()),
                         over={k: float((d > k).mean()) for k in PX_WINDOWS})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--weight', default='best_model.pth')
    p.add_argument('--tag', default='')
    p.add_argument('--arch', default='baseline')
    p.add_argument('--unet_style', default='plain')
    p.add_argument('--unet_base', type=int, default=64)
    p.add_argument('--vit_layers', type=int, default=0)
    p.add_argument('--img_size', type=int, default=224)
    p.add_argument('--train_subset', default='SPARC')
    p.add_argument('--test_subset', default='Zhongnan')
    p.add_argument('--ddbe', type=int, default=0)
    p.add_argument('--ddbe_hf_op', default='haar')
    p.add_argument('--ddbe_nolf', type=int, default=0)
    p.add_argument('--bdfr_v2', type=int, default=0)
    p.add_argument('--bdfr_wave_op', default='haar')
    p.add_argument('--bdfr_nolf', type=int, default=0)
    p.add_argument('--dec_wrmm', type=int, default=0)
    p.add_argument('--dec_wrmm_op', default='haar')
    p.add_argument('--dec_wrmm_mlkm', type=int, default=0)
    p.add_argument('--dec_wrmm_nolf', type=int, default=0)
    p.add_argument('--fgr', type=int, default=0)
    p.add_argument('--fgr_mode', default='whole', choices=['whole', 'band'])
    p.add_argument('--fgr_pos', default='dec', choices=['dec', 'enc', 'skip'])
    p.add_argument('--couple', type=int, default=0)
    p.add_argument('--bn_adapt', type=int, default=0)
    p.add_argument('--eval_bs', type=int, default=1)
    p.add_argument('--a0_prep', type=int, default=1)
    p.add_argument('--out', default=os.path.join('logs', 'queue', 'rhd_side_diag.csv'))
    args = p.parse_args()

    ckpt = os.path.join(args.ckpt, args.weight) if os.path.isdir(args.ckpt) else args.ckpt
    snap = os.path.basename(os.path.dirname(ckpt))
    net = build_model(args).cuda()
    net.load_state_dict(_as_state(ckpt))
    net.eval()

    from datasets.dataset_carotid import CarotidDataset
    test_set = CarotidDataset(root=ROOT_PATH,
                              list_file=os.path.join(LIST_DIR, args.test_subset, 'test.txt'),
                              split='test', img_size=args.img_size, use_wavelet=False,
                              a0_proto=bool(args.a0_prep))
    loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=0)
    print('[diag] %s | %s -> %s | %d cases' % (snap, args.train_subset, args.test_subset, len(test_set)))

    rows = []
    with torch.no_grad():
        for batch in loader:
            out = net(batch['image'].cuda())
            logits = out['out'] if isinstance(out, dict) else (
                out[0] if isinstance(out, (tuple, list)) else out)
            pred = (torch.argmax(logits, dim=1).cpu().numpy()[0] > 0).astype(np.uint8)
            gt = (batch['label'].cpu().numpy()[0] > 0).astype(np.uint8)
            st = side_stats(pred, gt)
            rows.append(dict(case=batch['case'][0],
                             extra_max=st['extra']['max'], miss_max=st['miss']['max'],
                             extra_mean=st['extra']['mean'], miss_mean=st['miss']['mean'],
                             extra_n=st['extra']['n'], miss_n=st['miss']['n'],
                             **{'extra_gt%d' % k: st['extra']['over'][k] for k in PX_WINDOWS},
                             **{'miss_gt%d' % k: st['miss']['over'][k] for k in PX_WINDOWS}))

    def col(k):
        return np.array([r[k] for r in rows], dtype=float)

    em, mm = col('extra_max'), col('miss_max')
    summary = dict(
        tag=args.tag or snap, n=len(rows),
        extra_max_mean=float(np.nanmean(em)), miss_max_mean=float(np.nanmean(mm)),
        hd_proxy_mean=float(np.nanmean(np.maximum(em, mm))),
        extra_mean_of_mean=float(np.nanmean(col('extra_mean'))),
        miss_mean_of_mean=float(np.nanmean(col('miss_mean'))),
        frac_extra_bigger=float(np.nanmean((em > mm).astype(float))),
        frac_miss_bigger=float(np.nanmean((mm > em).astype(float))),
    )
    for k in PX_WINDOWS:
        summary['extra_frac_over_%d' % k] = float(np.nanmean(col('extra_gt%d' % k)))
        summary['miss_frac_over_%d' % k] = float(np.nanmean(col('miss_gt%d' % k)))
    print('[diag] ' + json.dumps(summary, ensure_ascii=False))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    keys = sorted(rows[0].keys())
    with open(args.out, 'w', newline='', encoding='utf-8') as f:
        import csv
        w = csv.writer(f)
        w.writerow(keys)
        for r in rows:
            w.writerow([r[k] for k in keys])
    print('[diag] per-case ->', args.out)


if __name__ == '__main__':
    main()
