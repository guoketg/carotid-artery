# -*- coding: utf-8 -*-
"""区域权重特征融合（--raf）冒烟：权重归一 / 形状 / 恒等起步 / 梯度 / 开关校验。

CPU 运行，不占卡：python scripts\\smoke_raf.py
"""
import os
import subprocess
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from networks.raf import RegionAwareFusion  # noqa: E402
from networks.unet import PlainUNet  # noqa: E402


def check(name, cond, detail=""):
    print('[%s] %s%s' % ('PASS' if cond else 'FAIL', name, (' | ' + detail) if detail else ''))
    return cond


def main():
    torch.manual_seed(0)
    B = 2
    s_list = [torch.randn(B, 64, 112, 112), torch.randn(B, 128, 56, 56), torch.randn(B, 256, 28, 28)]
    m = torch.randn(B, 32, 224, 224)
    base = torch.randn(B, 32, 224, 224)
    mod = RegionAwareFusion((64, 128, 256), m_ch=32, c=32, pool=28, out_ch=32)
    mod.eval()
    ok = True

    with torch.no_grad():
        w = mod.region_weight(s_list)
        ok &= check('region weight shape', w.shape == (B, 3, 28, 28), str(tuple(w.shape)))
        sums = w.sum(dim=1)
        ok &= check('weight sums to 1 per pixel',
                    float((sums - 1).abs().max()) < 1e-5,
                    'max|sum-1|=%.2e' % float((sums - 1).abs().max()))

        y = mod(s_list, m, base)
        ok &= check('identity at init (out zero-init)', torch.equal(y, base),
                    'max|y-base|=%.3e' % float((y - base).abs().max()))

    # 非零输出核：改写生效、数值有限、对 α / region / proj / out 全有梯度
    with torch.no_grad():
        mod.out.weight.normal_(0, 0.02)
        mod.out.bias.zero_()
    y2 = mod(s_list, m, base)
    y2.mean().backward()
    ok &= check('nonzero fusion changes output',
                float((y2 - base).abs().max()) > 0 and torch.isfinite(y2).all(),
                'max|y-base|=%.3e' % float((y2 - base).abs().max()))
    gaps = {
        'out': mod.out.weight.grad.abs().max().item(),
        'alpha': mod.alpha.grad.abs().max().item(),
        'proj0': mod.proj[0][0].weight.grad.abs().max().item(),
        'region2': mod.region[2][0].weight.grad.abs().max().item(),
        'm_proj': mod.m_proj[0].weight.grad.abs().max().item(),
    }
    ok &= check('gradients reach all branches',
                all(v > 0 for v in gaps.values()),
                ', '.join('%s=%.1e' % kv for kv in gaps.items()))

    # 整网：同一 seed 下挂载版与基线版初始输出逐位一致（RNG 对齐纪律）
    torch.manual_seed(7)
    a = PlainUNet(in_channels=1, num_classes=2, base_channel=32).eval()
    torch.manual_seed(7)
    b = PlainUNet(in_channels=1, num_classes=2, base_channel=32, raf=True).eval()
    torch.manual_seed(11)
    x = torch.randn(1, 1, 224, 224)
    with torch.no_grad():
        ya, yb = a(x), b(x)
    ok &= check('net identity at init vs baseline', torch.equal(ya, yb),
                'max|diff|=%.3e' % float((ya - yb).abs().max()))

    n_a = sum(p.numel() for p in a.parameters())
    n_b = sum(p.numel() for p in b.parameters())
    print('[INFO] params: baseline=%.3f M, +raf=%.3f M, delta=%.3f M (+%.1f%%)'
          % (n_a / 1e6, n_b / 1e6, (n_b - n_a) / 1e6, 100.0 * (n_b - n_a) / n_a))

    # 整网梯度：融合输出核走一步后，raf 参数能收到梯度
    with torch.no_grad():
        b.raf.out.weight.normal_(0, 0.02)
        b.raf.out.bias.zero_()
    b.train()
    yb2 = b(x)
    yb2.mean().backward()
    g_raf = sum(p.grad.abs().max().item() for p in b.raf.parameters() if p.grad is not None)
    ok &= check('net grads reach raf', g_raf > 0, 'sum max|g|=%.3e' % g_raf)

    # R50 + DecoderCup 宿主：同一 seed 下挂载版与基线逐位一致
    from networks import vit_seg_configs as vcfg
    from networks.vit_seg_modeling import VisionTransformer as ViT_seg

    def build_r50(with_raf):
        torch.manual_seed(7)
        cfg = vcfg.get_r50_b16_config()
        cfg.n_classes = 2
        cfg.n_skip = 3
        cfg.patches.grid = (14, 14)
        return ViT_seg(cfg, img_size=224, num_classes=2, raf=with_raf).eval()

    ra, rb = build_r50(False), build_r50(True)
    with torch.no_grad():
        ya, yb = ra(x), rb(x)
    ok &= check('R50 host identity at init vs baseline', torch.equal(ya, yb),
                'max|diff|=%.3e' % float((ya - yb).abs().max()))
    with torch.no_grad():
        rb.decoder.raf.out.weight.normal_(0, 0.02)
        rb.decoder.raf.out.bias.zero_()
    yb3 = rb(x)
    ok &= check('R50 host fusion changes output',
                yb3.shape == ya.shape and float((yb3 - ya).abs().max()) > 0,
                'shape=%s, max|diff|=%.3e' % (tuple(yb3.shape),
                                              float((yb3 - ya).abs().max())))
    n_rb = sum(p.numel() for p in rb.parameters())
    n_ra = sum(p.numel() for p in ra.parameters())
    print('[INFO] R50 params: baseline=%.3f M, +raf=%.3f M, delta=%.3f M'
          % (n_ra / 1e6, n_rb / 1e6, (n_rb - n_ra) / 1e6))

    # train.py 开关校验：宿主限制与互斥
    py = os.path.join(ROOT, 'venv', 'Scripts', 'python.exe')
    py = py if os.path.exists(py) else sys.executable
    base = [py, os.path.join(ROOT, 'train.py'), '--dataset', 'Carotid', '--max_epochs', '1',
            '--root_path', os.path.join(ROOT, 'datasets')]

    def run(extra):
        return subprocess.run(base + extra, cwd=ROOT, capture_output=True, text=True,
                              timeout=300).returncode

    r1 = run(['--arch', 'xnet', '--raf', '1'])
    ok &= check('train.py rejects --raf on non-default host', r1 == 2, 'exit=%d' % r1)
    r2 = run(['--arch', 'unet', '--unet_style', 'plain', '--raf', '1', '--ddbe', '4'])
    ok &= check('train.py rejects --raf + other rewrite arm', r2 == 2, 'exit=%d' % r2)

    print('\nRESULT: %s' % ('ALL PASS' if ok else 'FAILURES PRESENT'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
