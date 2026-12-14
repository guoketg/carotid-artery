# coding=utf-8
"""跨中心零样本评测（a0 协议）：某中心训练出的权重，直接在另一中心 test 集上推理。

与 eval_cross_center.py 的区别（那份是 11-19 的 c2d 老协议，只能评 epo200/epoch_199）：
  ① 列表用 ./lists/lists_official（SPARC 160 例 / Zhongnan 191 例），不再用 lists_Carotid2D；
  ② 权重取 a0 的 best-val 选模结果 best_model.pth（全量 state_dict）；
  ③ 覆盖 a0 现役口径：PlainUNet / R50(vitL0) 宿主，DDBE v1 的 lapf+nolf、bdfr_v2 的 lapf+nolf、
     解码器 WRDM 的 lapf（无低频，故不带 nolf）；
  ④ 逐例写 csv 到 --out，便于做配对检验。

用法：
  python eval_cross_center_a0.py --ckpt <a0 快照目录> --arch unet --unet_style plain \
      --test_subset Zhongnan --out logs/queue/cross_center_a0.csv
  python eval_cross_center_a0.py --ckpt <..> --arch baseline --vit_layers 0 --bdfr_v2 1 \
      --bdfr_wave_op lapf --bdfr_nolf 1 --test_subset SPARC
"""
import argparse
import csv
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from metrics_carotid import compute_case_metrics, original_grid_pair, summarize
from networks.vit_seg_modeling import CONFIGS as CONFIGS_ViT_seg
from networks.vit_seg_modeling import VisionTransformer as ViT_seg

ROOT_PATH = r'E:\mkl\code\datasets\Carotid2D'
LIST_DIR = './lists/lists_official'
OUT_CSV = os.path.join('logs', 'queue', 'cross_center_a0.csv')
CASE_CSV_DIR = os.path.join('logs', 'queue', 'cross_center_a0_cases')
CSV_HEADER = ['tag', 'ckpt', 'arch', 'train_subset', 'test_subset', 'epoch',
              'dice', 'assd', 'hd95', 'hd', 'abs_delta_area', 'n']


def _as_state(path):
    state = torch.load(path, map_location='cpu')
    if isinstance(state, dict) and 'model' in state and not any(
            k.endswith('.weight') for k in state.keys()):
        state = state['model']
    return {k.replace('module.', '', 1): v for k, v in state.items()}


def build_model(args):
    if args.arch == 'unet':
        if args.unet_style == 'plain':
            from networks.unet import PlainUNet as Cls
            extra = dict(base_channel=args.unet_base)
        else:
            from networks.unet import UNet as Cls
            extra = {}
        return Cls(in_channels=1, num_classes=2, **extra,
                   ddbe_level=args.ddbe, ddbe_hf_op=args.ddbe_hf_op,
                   ddbe_nolf=bool(args.ddbe_nolf),
                   fgr=bool(args.fgr), fgr_mode=args.fgr_mode,
                   fgr_pos=args.fgr_pos, fgr_band=args.fgr_band,
                   couple=bool(args.couple),
                   fgr_cross=bool(args.fgr_cross), fgr_cross_diff=bool(args.fgr_cross_diff),
                   dec_wrmm=args.dec_wrmm, dec_wrmm_op=args.dec_wrmm_op,
                   dec_wrmm_mlkm=args.dec_wrmm_mlkm,
                   dec_wrmm_nolf=args.dec_wrmm_nolf)
    if args.arch == 'baseline':
        config_vit = CONFIGS_ViT_seg['R50-ViT-B_16']
        config_vit.n_classes = 2
        config_vit.n_skip = 3
        config_vit.transformer.num_layers = args.vit_layers
        config_vit.patches.grid = (int(args.img_size / 16), int(args.img_size / 16))
        return ViT_seg(config_vit, img_size=args.img_size, num_classes=2,
                       ddbe_level=args.ddbe, ddbe_hf_op=args.ddbe_hf_op,
                       ddbe_nolf=bool(args.ddbe_nolf),
                       bdfr_v2=bool(args.bdfr_v2), bdfr_ddbe=True,
                       bdfr_wave_op=args.bdfr_wave_op,
                       bdfr_nolf=bool(args.bdfr_nolf),
                       fgr=bool(args.fgr), fgr_mode=args.fgr_mode,
                       fgr_pos=args.fgr_pos, fgr_band=args.fgr_band,
                       fgr_cross=bool(args.fgr_cross), fgr_cross_diff=bool(args.fgr_cross_diff),
                       dec_wrmm=args.dec_wrmm, dec_wrmm_op=args.dec_wrmm_op,
                       dec_wrmm_mlkm=args.dec_wrmm_mlkm,
                       dec_wrmm_nolf=args.dec_wrmm_nolf)
    raise SystemExit('未接 arch=%s' % args.arch)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True, help='快照目录（取 best_model.pth 或 --weight 指定文件名）')
    p.add_argument('--weight', default='best_model.pth')
    p.add_argument('--tag', default='')
    p.add_argument('--arch', default='unet', choices=['unet', 'baseline'])
    p.add_argument('--unet_style', default='plain', choices=['plain', 'res'])
    p.add_argument('--unet_base', type=int, default=64)
    p.add_argument('--vit_layers', type=int, default=0)
    p.add_argument('--img_size', type=int, default=224)
    p.add_argument('--train_subset', default='SPARC')
    p.add_argument('--test_subset', default='Zhongnan')
    p.add_argument('--epoch', type=int, default=99)
    p.add_argument('--root_path', default=ROOT_PATH, help='影像根目录；新机器用 --root_path 覆盖')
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
    p.add_argument('--fgr_cross', type=int, default=0)
    p.add_argument('--fgr_cross_diff', type=int, default=0)
    p.add_argument('--fgr', type=int, default=0, help='FGR 频门改写（解码器四级，a0 的 fgr 快照均为此档）')
    p.add_argument('--fgr_mode', default='whole', choices=['whole', 'band'])
    p.add_argument('--fgr_pos', default='dec', choices=['dec', 'enc', 'skip'])
    p.add_argument('--fgr_band', default='lapf', choices=['lapf', 'split'],
                   help='FGR 频带档；历史 split 快照需显式 --fgr_band split')
    p.add_argument('--couple', type=int, default=0,
                   help='FGR 编码器门回注 DDBE（仅 --arch unet + --ddbe 4 + --fgr_pos enc）')
    p.add_argument('--bn_adapt', type=int, default=0,
                   help='测试时只用目标域数据重估 BN 统计量（不改权重、不反传），再推理')
    p.add_argument('--eval_bs', type=int, default=1,
                   help='推理 batch（默认 1）；--bn_adapt 1 时建议 ≥8，避免单例统计量把 BN 带偏')
    p.add_argument('--a0_prep', type=int, default=1,
                   help='a0 数据链（resize 双线性 + 1~99 分位 min-max）；评测必须与训练一致，默认 1')
    p.add_argument('--out', default=OUT_CSV)
    p.add_argument('--case_out', default='')
    args = p.parse_args()

    ckpt = os.path.join(args.ckpt, args.weight) if os.path.isdir(args.ckpt) else args.ckpt
    if not os.path.exists(ckpt):
        raise SystemExit('权重不存在: %s' % ckpt)
    snap = os.path.basename(os.path.dirname(ckpt))

    net = build_model(args).cuda()
    net.load_state_dict(_as_state(ckpt))
    net.eval()

    from datasets.dataset_carotid import CarotidDataset
    test_set = CarotidDataset(root=args.root_path,
                              list_file=os.path.join(LIST_DIR, args.test_subset, 'test.txt'),
                              split='test', img_size=args.img_size, use_wavelet=False,
                              a0_proto=bool(args.a0_prep))
    loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=0)
    print('[xcenter-a0] %s | %s -> %s | %d cases' % (snap, args.train_subset, args.test_subset, len(test_set)))

    if args.bn_adapt:
        # 只用目标域数据重估 BN 的 running 统计量：BN 置 train + 累积平均，其余模块保持 eval，
        # 不反传、不改任何可学习参数，等于 Tent 的"统计量更新"那一半。
        # 统计量按 --eval_bs 的大 batch 累积（bs=1 时每个"批"只有一张图，统计量是噪声）。
        bn_types = (torch.nn.BatchNorm2d, torch.nn.BatchNorm1d, torch.nn.SyncBatchNorm)
        for m in net.modules():
            if isinstance(m, bn_types):
                m.reset_running_stats()
                m.momentum = None
                m.train()
        stat_loader = DataLoader(test_set, batch_size=args.eval_bs, shuffle=False, num_workers=0)
        with torch.no_grad():
            for batch in stat_loader:
                net(batch['image'].cuda())
        net.eval()
        print('[xcenter-a0] BN 统计量已在目标域 %d 例（bs=%d）上重估'
              % (len(test_set), args.eval_bs))

    records = []
    with torch.no_grad():
        for batch in loader:
            out = net(batch['image'].cuda())
            logits = out['out'] if isinstance(out, dict) else (
                out[0] if isinstance(out, (tuple, list)) else out)
            pred = torch.argmax(logits, dim=1).cpu().numpy()[0]
            pred_o, gt_o, spacing = original_grid_pair(pred, args.root_path, batch['case'][0])
            rec = compute_case_metrics(pred_o, gt_o, spacing=spacing)
            rec['case'] = batch['case'][0]
            records.append(rec)

    s = summarize(records)
    row = [args.tag or snap, ckpt, args.arch, args.train_subset, args.test_subset, args.epoch,
           round(s['dice']['mean'] * 100, 2), round(s['assd']['mean'], 4),
           round(s['hd95']['mean'], 4), round(s['hd']['mean'], 4),
           round(s['abs_delta_area']['mean'], 4), s['n_cases']]
    print('[xcenter-a0] dice=%.2f assd=%.4f hd95=%.4f hd=%.4f |dA|=%.4f n=%d'
          % (row[6], row[7], row[8], row[9], row[10], row[11]))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    new_file = not os.path.exists(args.out)
    with open(args.out, 'a', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(CSV_HEADER)
        w.writerow(row)

    if args.case_out:
        os.makedirs(os.path.dirname(args.case_out), exist_ok=True)
        with open(args.case_out, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['case', 'dice', 'assd', 'hd95', 'hd', 'delta_area'])
            for r in records:
                w.writerow([r['case'], r['dice'], r['assd'], r['hd95'], r['hd'], r['delta_area']])
        print('[xcenter-a0] case csv ->', args.case_out)


if __name__ == '__main__':
    main()

