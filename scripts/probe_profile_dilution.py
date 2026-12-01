# -*- coding: utf-8 -*-
"""三种剖面在同样两种扰动下的读数对照（讲解用，CPU，零训练）。"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import regional_hd_loss  # noqa: E402

H = W = 224


def disk(cy, cx, r):
    yy, xx = np.mgrid[0:H, 0:W]
    return ((yy - cy) ** 2 + (xx - cx) ** 2) <= r * r


def lg_of(mask):
    p = torch.tensor(mask.astype(np.float32) * 0.9 + 0.05).clamp(1e-6, 1 - 1e-6)
    return torch.stack([torch.zeros_like(p), torch.log(p / (1 - p))], 0).unsqueeze(0)


def val(pred, gt, profile, **kw):
    g = torch.from_numpy(gt[None, None].astype(np.float32))
    return float(regional_hd_loss(lg_of(pred), g, term='sym', profile=profile,
                                  **kw).detach())


gt = disk(112, 112, 19)
blob = disk(112, 190, 4)                     # 远端错检，距标注约 54 px
rng = np.random.default_rng(0)
band = disk(112, 112, 23) & (~gt)
ys, xs = np.where(band)
n_near = min(500, len(ys))
sel = rng.choice(len(ys), size=n_near, replace=False)
near = np.zeros((H, W), bool)
near[ys[sel], xs[sel]] = True                # 贴边错检（距标注 1~4 px）

gt_big = disk(112, 112, 40)
blob_s = disk(112, 112 + 19 + 20 + 4, 4)
blob_b = disk(112, 112 + 40 + 20 + 4, 4)

cfg = [('mean', dict(iters=6)), ('tail', dict(iters=6, p=4.0)),
       ('topk', dict(topk=16, topk_scale=16.0))]

print('扰动一：远端错检不变，另掺 %d 个贴边错检（误差像素个数 %d -> %d）'
      % (n_near, int(blob.sum()), int(blob.sum()) + n_near))
print('%-6s %10s %10s %9s' % ('剖面', '掺之前', '掺之后', '变化'))
for name, kw in cfg:
    a = val(gt | blob, gt, name, **kw)
    b = val(gt | blob | near, gt, name, **kw)
    print('%-6s %10.6f %10.6f %+8.1f%%' % (name, a, b, 100 * (b / a - 1)))

print('\n扰动二：远端错检与边界距离不变，标注与预测同步放大（面积 1135 -> 5027）')
print('%-6s %10s %10s %9s' % ('剖面', '小前景', '大前景', '变化'))
for name, kw in cfg:
    a = val(gt | blob_s, gt, name, **kw)
    b = val(gt_big | blob_b, gt_big, name, **kw)
    print('%-6s %10.6f %10.6f %+8.1f%%' % (name, a, b, 100 * (b / a - 1)))

print('\n余弦对应夹角与高维零假设：')
d = 2 * H * W
for c in (0.673, 0.651, 0.186, 0.087, 0.090):
    print('  cos %+.3f -> 夹角 %5.1f 度，相当于随机基线的 %5.1f 个标准差'
          % (c, np.degrees(np.arccos(c)), c * np.sqrt(d)))
print('  （d=%d 维，随机向量 cos 的标准差 = 1/sqrt(d) = %.5f）' % (d, 1 / np.sqrt(d)))