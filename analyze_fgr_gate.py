# coding=utf-8
"""FGR 谱门作为跨中心不确定性代理的可行性验证（2026-11-25，纯推理）。

问题：FGR 的门 w = σ(Linear(DCT 谱描述子)) 是逐通道标量（前 C 列管 hf、后 C 列管 lf），
四级各有一门。若目标域图像的谱描述子落在训练分布外，门应当表现出"不确定"
（即 w 挤在 0.5 附近、饱和度低、二元熵高），而这恰好可以在推理时零成本读出。

做法：把每个 FGR 模块的 forward 包一层强制 return_gate=True，逐例收集
      四级 × 2C 个门值，聚合出三个标量：
        gate_mean = mean(w)
        gate_sat  = mean(|2w-1|)          （饱和度：越接近 1 越"有把握"）
        gate_ent  = mean H(w)             （逐门二元熵，0.693 = 完全不确定）
      再与逐例 Dice 误差 (100-dice) 做 Spearman，并按误差四分位看均值的单调性。

结论用途：若 Spearman 显著且最差四分位的 gate_ent 明显更高，则可把"门熵"
直接做成跨中心部署时的拒诊/复审信号（零参数、零训练），写进论文的分析节。
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_cross_center_a0 import ROOT_PATH, LIST_DIR, build_model, _as_state
from metrics_carotid import compute_case_metrics, original_grid_pair
from networks.fgr import FGR

OUT_CSV = os.path.join('logs', 'queue', 'fgr_gate_probe.csv')


def wrap_gate_modules(net, sink):
    """把 net 里所有 FGR 的 forward 换成强制导出门的版本，门值追加进 sink。"""
    targets = [m for m in net.modules() if isinstance(m, FGR)]
    for m in targets:
        orig = m.forward

        def hooked(x, _orig=orig, _m=m, _sink=sink):
            y, w = _orig(x, return_gate=True)
            _sink.append(w.detach().float().cpu())
            return y

        m.forward = hooked
    return len(targets)


def gate_stats(ws):
    w = torch.cat([x.flatten() for x in ws])          # 四级 × 2C 全部门值
    p = w.clamp(1e-6, 1 - 1e-6)
    ent = -(p * torch.log(p) + (1 - p) * torch.log(1 - p))
    return float(w.mean()), float((2 * w - 1).abs().mean()), float(ent.mean())


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--tag', default='')
    p.add_argument('--arch', default='unet', choices=['unet', 'baseline'])
    p.add_argument('--unet_style', default='plain')
    p.add_argument('--unet_base', type=int, default=64)
    p.add_argument('--vit_layers', type=int, default=0)
    p.add_argument('--img_size', type=int, default=224)
    p.add_argument('--train_subset', default='SPARC')
    p.add_argument('--test_subset', default='Zhongnan')
    p.add_argument('--fgr', type=int, default=1)
    p.add_argument('--fgr_mode', default='whole')
    p.add_argument('--fgr_pos', default='dec')
    p.add_argument('--a0_prep', type=int, default=1)
    p.add_argument('--ddbe', type=int, default=0)
    p.add_argument('--ddbe_hf_op', default='lapf')
    p.add_argument('--ddbe_nolf', type=int, default=1)
    p.add_argument('--bdfr_v2', type=int, default=0)
    p.add_argument('--bdfr_wave_op', default='lapf')
    p.add_argument('--bdfr_nolf', type=int, default=1)
    p.add_argument('--dec_wrmm', type=int, default=0)
    p.add_argument('--dec_wrmm_op', default='lapf')
    p.add_argument('--dec_wrmm_mlkm', type=int, default=0)
    p.add_argument('--dec_wrmm_nolf', type=int, default=0)
    p.add_argument('--couple', type=int, default=0)
    p.add_argument('--device', default='cuda')
    p.add_argument('--out', default=OUT_CSV)
    args = p.parse_args()

    dev = torch.device(args.device)
    net = build_model(args).to(dev)
    net.load_state_dict(_as_state(args.ckpt))
    net.eval()
    sink = []
    n_mod = wrap_gate_modules(net, sink)
    print('[gate] %s | FGR 模块 %d 个 | %s->%s' % (args.tag, n_mod, args.train_subset, args.test_subset))

    from datasets.dataset_carotid import CarotidDataset
    ds = CarotidDataset(root=ROOT_PATH, list_file=os.path.join(LIST_DIR, args.test_subset, 'test.txt'),
                        split='test', img_size=args.img_size, use_wavelet=False,
                        a0_proto=bool(args.a0_prep))
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    rows = []
    with torch.no_grad():
        for batch in loader:
            sink.clear()
            out = net(batch['image'].to(dev))
            logits = out['out'] if isinstance(out, dict) else (
                out[0] if isinstance(out, (tuple, list)) else out)
            pred = torch.argmax(logits, dim=1).cpu().numpy()[0]
            pred_o, gt_o, spacing = original_grid_pair(pred, ROOT_PATH, batch['case'][0])
            rec = compute_case_metrics(pred_o, gt_o, spacing=spacing)
            gm, gs, ge = gate_stats(sink)
            prob = torch.softmax(logits.float(), dim=1)
            pe = float((-(prob * prob.clamp_min(1e-8).log()).sum(dim=1)).mean().cpu())
            rows.append({'tag': args.tag, 'case': batch['case'][0], 'dice': rec['dice'] * 100,
                         'gate_mean': gm, 'gate_sat': gs, 'gate_ent': ge, 'pred_ent': pe})

    dice = np.array([r['dice'] for r in rows])
    ent = np.array([r['gate_ent'] for r in rows])
    sat = np.array([r['gate_sat'] for r in rows])
    gm = np.array([r['gate_mean'] for r in rows])
    err = 100.0 - dice

    rho_ent = spearman(ent, err)
    rho_sat = spearman(sat, err)
    rho_mean = spearman(gm, err)

    # 按 Dice 误差四分位看门统计的单调性
    qs = np.quantile(err, [0.25, 0.5, 0.75])
    groups = [err <= qs[0], (err > qs[0]) & (err <= qs[1]),
              (err > qs[1]) & (err <= qs[2]), err > qs[2]]
    print('[gate] n=%d dice=%.2f' % (len(rows), dice.mean()))
    print('[gate] Spearman  ent=%+.3f  sat=%+.3f  mean=%+.3f  (对 100-dice 误差)' % (rho_ent, rho_sat, rho_mean))
    print('[gate] 误差四分位 gate_ent 均值: %s' %
          ' | '.join('%.4f(n=%d)' % (ent[g].mean() if g.sum() else float('nan'), g.sum()) for g in groups))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    new = not os.path.exists(args.out)
    with open(args.out, 'a', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        if new:
            w.writerow(['tag', 'case', 'dice', 'gate_mean', 'gate_sat', 'gate_ent', 'pred_ent'])
        for r in rows:
            w.writerow([r['tag'], r['case'], round(r['dice'], 2), round(r['gate_mean'], 4),
                        round(r['gate_sat'], 4), round(r['gate_ent'], 4), round(r['pred_ent'], 4)])
    print('[gate] rows -> %s' % args.out)


if __name__ == '__main__':
    main()

