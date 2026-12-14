# coding=utf-8
"""CPU 冒烟：门控加权区域 HD 损失（--loss rhd --rhd_gate 1，2026-11-25）。

检查项：
  1. utils.regional_hd_loss 在 gate_map=None 与 gamma=0 时数值逐位一致（历史口径不变）；
  2. gamma>0 时数值改变但仍有限、仍可反传（掩码本身 detach）；
  3. PlainUNet(fgr=True) 在 224² 上前向，fgr_modules[0].last_gated_hf 形状/归一化正确，
     门控融合核与 gate 都拿到梯度（说明掩码没有掐断主干梯度）；
  4. FGR(export_hf=False) 行为与历史一致：last_gated_hf 为 None；
  5. train.py 旗标校验：--rhd_gate 缺 --fgr / 缺 --loss rhd / 配 --cons_w 时必须 exit 2。
"""
import os
import subprocess
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FAIL = []


def check(name, cond, extra=''):
    print(('  OK  ' if cond else '  FAIL') + '  ' + name + (('  | ' + extra) if extra else ''))
    if not cond:
        FAIL.append(name)


def main():
    torch.manual_seed(0)
    from utils import regional_hd_loss

    logits = torch.randn(2, 2, 64, 64, requires_grad=True)
    label = (torch.rand(2, 1, 64, 64) > 0.6).float()

    base = regional_hd_loss(logits, label, term='sym', iters=6)
    zero = regional_hd_loss(logits, label, term='sym', iters=6,
                            gate_map=torch.rand(2, 1, 64, 64), gate_gamma=0.0)
    check('gate_map=None 与 gamma=0 逐位一致', float((base - zero).abs()) < 1e-7,
          'base=%.6f zero=%.6f' % (base.item(), zero.item()))

    mask = torch.zeros(2, 1, 64, 64)
    mask[:, :, :32] = 1.0                      # 只在上半张图加权，差异应当可测
    gated = regional_hd_loss(logits, label, term='sym', iters=6,
                            gate_map=mask, gate_gamma=3.0)
    check('gamma>0 数值改变且有限', torch.isfinite(gated) and abs(float(gated - base)) > 1e-4,
          'gated=%.6f base=%.6f' % (gated.item(), base.item()))
    gated.backward(retain_graph=True)
    check('门控项对 logits 有梯度', logits.grad is not None and float(logits.grad.abs().sum()) > 0)

    # 多尺度掩码（模拟 224 输出 + 28² 门图）应当被插值到输出尺寸
    small = torch.rand(2, 1, 28, 28)
    g2 = regional_hd_loss(logits, label, term='sym', iters=6, gate_map=small, gate_gamma=1.0)
    check('掩码尺寸自动插值', torch.isfinite(g2), 'val=%.6f' % g2.item())

    from networks.unet import PlainUNet
    net = PlainUNet(in_channels=1, num_classes=2, base_channel=64, fgr=True)
    check('PlainUNet 建出 4 个 FGR 级', len(net.fgr_modules) == 4)
    x = torch.randn(2, 1, 224, 224)
    y = net(x)
    logits2 = y['out'] if isinstance(y, dict) else (y[0] if isinstance(y, (tuple, list)) else y)
    check('224² 前向输出形状', tuple(logits2.shape) == (2, 2, 224, 224), str(tuple(logits2.shape)))
    check('export_hf 关闭时 last_gated_hf 为 None', net.fgr_modules[0].last_gated_hf is None)

    for m in net.fgr_modules:
        m.export_hf = True
    # 门在零初始化下第一步梯度恒为 0（fuse 权重为 0，链式乘积为 0），这不是 bug；
    # 先给最浅一级的 fuse 一点非零权重（必须在 forward 之前改，否则版本计数会冲突）。
    with torch.no_grad():
        max(net.fgr_modules, key=lambda m: int(m.dct_base.shape[-1])).fuse.weight.normal_(0, 0.01)
    y = net(x)
    logits3 = y['out'] if isinstance(y, dict) else (y[0] if isinstance(y, (tuple, list)) else y)
    top = max(net.fgr_modules, key=lambda m: int(m.dct_base.shape[-1]))
    gm = top.last_gated_hf
    check('门控高频图形状 (B,1,224,224)', gm is not None and tuple(gm.shape) == (2, 1, 224, 224),
          str(None if gm is None else tuple(gm.shape)))
    check('门控高频图为非负且非常数', float(gm.min()) >= 0 and float(gm.std()) > 0,
          'min=%.4f std=%.4f' % (float(gm.min()), float(gm.std())))
    check('门控高频图 detach（不参与反传）', not gm.requires_grad)

    norm = gm / (gm.amax(dim=(2, 3), keepdim=True) + 1e-6)
    check('逐图归一化后落在 [0,1]', float(norm.max()) <= 1.0 + 1e-6 and float(norm.min()) >= 0)

    lab2 = (torch.rand(2, 2, 224, 224) > 0.7).float()[:, :1]
    loss = regional_hd_loss(logits3, lab2, term='sym', iters=6, gate_map=norm, gate_gamma=1.0)
    loss.backward()
    g_fuse = top.fuse.weight.grad
    g_gate = top.gate.weight.grad
    check('fuse 拿到梯度（掩码没掐断主干）', g_fuse is not None and float(g_fuse.abs().sum()) > 0)
    check('gate 拿到梯度', g_gate is not None and float(g_gate.abs().sum()) > 0)

    # 旗标校验（train.py 在 parser.error 前就退出，不会真去读数据）
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    py = sys.executable
    cases = [
        (['--dataset', 'Carotid', '--loss', 'rhd', '--rhd_gate', '1', '--arch', 'unet',
          '--unet_style', 'plain', '--subset', 'SPARC'], 'rhd_gate'),
        (['--dataset', 'Carotid', '--loss', 'bce_dice', '--rhd_gate', '1', '--fgr', '1',
          '--arch', 'unet', '--subset', 'SPARC'], 'rhd_gate'),
        (['--dataset', 'Carotid', '--loss', 'rhd', '--rhd_gate', '1', '--fgr', '1',
          '--cons_w', '0.5', '--arch', 'unet', '--subset', 'SPARC'], 'cons_w'),
    ]
    for args, token in cases:
        r = subprocess.run([py, 'train.py'] + args, cwd=root, capture_output=True, text=True)
        check('train.py 拒绝 %s' % ' '.join(args[-6:]), r.returncode == 2 and token in (r.stderr or ''),
              'rc=%d' % r.returncode)

    print('\nSMOKE RESULT:', 'PASS' if not FAIL else ('FAIL %s' % FAIL))
    return 0 if not FAIL else 1


if __name__ == '__main__':
    sys.exit(main())
