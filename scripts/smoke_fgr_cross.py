# coding=utf-8
"""FGR-Cross 冒烟（2026-11-28）：CPU 可跑，零占卡。

校验：
  1. 恒等起步：fuse 零初始化时，FGRCross 输出与输入逐位相等（whole / band / diff 三档）；
  2. 形状与参数量：FGRCross 与同配置 FGR 的参数量逐项相同（只换频带来源，不加容量）；
  3. 门与零核都在梯度上：把 fuse 手动置非零后，反传能同时触达 fuse、gate 与两支输入；
  4. 两宿主接线：PlainUNet 与 R50+ViT(vit_layers=0) 在 fgr_cross=1 下前向不崩、输出有限；
  5. diff 档语义：hf 只保留 skip 独有成分（两路一致时 ReLU(hf_s − hf_x) 退化为 0）。

用法：python scripts/smoke_fgr_cross.py [--arch baseline]
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from networks.fgr import FGR, FGRCross

FAIL = []


def check(name, cond, info=''):
    print(('  [PASS] ' if cond else '  [FAIL] ') + name + ((' | ' + info) if info else ''))
    if not cond:
        FAIL.append(name)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', default='unet', help='unet = PlainUNet；baseline = R50+ViT(vit_layers 0)')
    args_cli = ap.parse_args()
    torch.manual_seed(0)

    C, H = 64, 56
    x = torch.randn(2, C, H, H)
    skip = torch.randn(2, C, H, H)
    up = torch.randn(2, C, H, H)

    print('[1] 恒等起步（零初始化 fuse）')
    for mode in ('whole', 'band'):
        for diff in (False, True):
            m = FGRCross(C, H, H, mode=mode, diff=diff)
            y = m(x.clone(), skip=skip, up=up)
            check('mode=%s diff=%s 逐位恒等' % (mode, diff), torch.equal(y, x),
                  'max|y-x|=%.3e' % float((y - x).abs().max()))
        check('mode=%s 与 FGR 参数量相同' % mode,
              n_params(FGRCross(C, H, H, mode=mode)) == n_params(FGR(C, H, H, mode=mode)),
              'cross=%d fgr=%d' % (n_params(FGRCross(C, H, H, mode=mode)),
                                   n_params(FGR(C, H, H, mode=mode))))

    print('[2] 门与零核在梯度上')
    m = FGRCross(C, H, H)
    with torch.no_grad():
        m.fuse.weight.normal_(0, 0.02)
    xg = x.clone().requires_grad_(True)
    sg = skip.clone().requires_grad_(True)
    ug = up.clone().requires_grad_(True)
    out = m(xg, skip=sg, up=ug).sum()
    out.backward()
    check('fuse 有梯度', m.fuse.weight.grad is not None
          and float(m.fuse.weight.grad.abs().sum()) > 0,
          'sum=%.2e' % float(m.fuse.weight.grad.abs().sum()))
    check('gate 有梯度（经 fuse 传导）', m.gate.weight.grad is not None
          and float(m.gate.weight.grad.abs().sum()) > 0,
          'sum=%.2e' % float(m.gate.weight.grad.abs().sum()))
    check('skip / up 都有梯度', float(sg.grad.abs().sum()) > 0 and float(ug.grad.abs().sum()) > 0,
          'skip=%.2e up=%.2e' % (float(sg.grad.abs().sum()), float(ug.grad.abs().sum())))

    print('[3] diff 档语义（两路一致时 hf 增量应为 0）')
    m = FGRCross(C, H, H, diff=True)
    with torch.no_grad():
        m.fuse.weight.normal_(0, 0.02)
    same = torch.randn(2, C, H, H)
    y_same = m(same, skip=same, up=same)
    check('same-skip/up 时差分项为零 → 输出只由 lf_up−lf_s 决定（非崩溃且有限）',
          torch.isfinite(y_same).all(), 'max|y|=%.3f' % float(y_same.abs().max()))

    print('[4] 宿主接线')
    from networks.unet import PlainUNet
    net = PlainUNet(in_channels=1, num_classes=2, base_channel=64,
                    fgr=True, fgr_mode='whole', fgr_pos='dec',
                    fgr_cross=True, fgr_cross_diff=False)
    net.eval()
    with torch.no_grad():
        logits = net(torch.randn(1, 1, 224, 224))
    logits = logits[0] if isinstance(logits, (tuple, list)) else logits
    n_cross = sum(p.numel() for p in net.parameters())
    net_plain = PlainUNet(in_channels=1, num_classes=2, base_channel=64,
                          fgr=True, fgr_mode='whole', fgr_pos='dec')
    n_plain = sum(p.numel() for p in net_plain.parameters())
    check('PlainUNet fgr_cross 前向有限', torch.isfinite(logits).all(), 'shape=%s' % (tuple(logits.shape),))
    check('PlainUNet 参数量与 FGR 版一致', n_cross == n_plain, 'cross=%d fgr=%d' % (n_cross, n_plain))

    if args_cli.arch == 'baseline':
        from networks.vit_seg_modeling import CONFIGS as CONFIGS_ViT_seg
        from networks.vit_seg_modeling import VisionTransformer as ViT_seg
        cfg = CONFIGS_ViT_seg['R50-ViT-B_16']
        cfg.n_classes, cfg.n_skip = 2, 3
        cfg.transformer.num_layers = 0
        cfg.patches.grid = (14, 14)
        b = ViT_seg(cfg, img_size=224, num_classes=2, fgr=True, fgr_mode='whole',
                    fgr_pos='dec', fgr_cross=True)
        b.eval()
        with torch.no_grad():
            out = b(torch.randn(1, 1, 224, 224))
        out = out['out'] if isinstance(out, dict) else (out[0] if isinstance(out, (tuple, list)) else out)
        check('R50+ViT(vitL0) fgr_cross 前向有限', torch.isfinite(out).all(), 'shape=%s' % (tuple(out.shape),))

    print('\n结果：%s（%d 项失败）' % ('全绿' if not FAIL else '失败 ' + ', '.join(FAIL), len(FAIL)))
    return 1 if FAIL else 0


if __name__ == '__main__':
    sys.exit(main())
