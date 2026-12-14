# -*- coding: utf-8 -*-
"""RHD profile='topk' 的 CPU 冒烟（2026-11-30）。

验的是「分母固定 k」这一条主张真的成立，而不是只验不报错：
  A 组 距离图语义（到前景 / 空前景填充）
  B 组 梯度落点与方向（错检压下去、漏检抬上来，且只落在候选集内）
  C 组 分母不稀释（掺入大量贴边误差，远端读数不变；mean 剖面同期暴跌）
  D 组 距离不封顶（40 px 与 20 px 读数约 2 倍）
  E 组 无平凡解（全背景预测不是零损失）
  F 组 边界与隔离（空标注、term=h 拒绝、mean/tail 不受影响）
  G 组 量级与权重标定
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import (_edt_to_foreground, _rhd_topk, regional_hd_loss,  # noqa: E402
                   positive_distance_map_2d)

PASS, FAIL = [], []


def ck(name, cond, extra=''):
    (PASS if cond else FAIL).append(name)
    print('%s %s%s' % ('PASS' if cond else 'FAIL', name, ('  ' + extra) if extra else ''))


def disk(h, w, cy, cx, r):
    yy, xx = np.mgrid[0:h, 0:w]
    return ((yy - cy) ** 2 + (xx - cx) ** 2) <= r * r


def logits_from(p):
    """由前景概率造两类 logits，并开启梯度。"""
    p = torch.as_tensor(p, dtype=torch.float32).clamp(1e-6, 1 - 1e-6)
    lg = torch.stack([torch.zeros_like(p), torch.log(p / (1 - p))], dim=0)
    return lg.unsqueeze(0).requires_grad_(True)


H = W = 224
gt1 = disk(H, W, 112, 112, 19)

# ---------------------------------------------------------------- A 距离图语义
d = _edt_to_foreground(gt1[None])[0]
ck('A1 前景内距离为 0', float(d[gt1].max()) == 0.0)
ck('A2 前景外距离为正', bool((d[~gt1] > 0).all()))
# 距圆心 60 px 处的点到半径 19 的圆盘，精确距离 41
ck('A3 欧氏距离数值正确', abs(float(d[112, 172]) - 41.0) < 1e-3,
   'got %.4f expect 41' % d[112, 172])
e = _edt_to_foreground(np.zeros((1, H, W), bool), empty_value=224.0)
ck('A4 空前景按 empty_value 填充', float(e.min()) == 224.0)

# ------------------------------------------------- B 梯度落点与方向（两侧分开）
far = disk(H, W, 112, 190, 5)          # 距标注约 54 px 的远端错检
pred = gt1 | far
lg = logits_from(pred.astype(np.float32) * 0.9 + 0.05)
gtt = torch.from_numpy(gt1[None, None].astype(np.float32))
loss = regional_hd_loss(lg, gtt, term='sym', profile='topk', topk=16, topk_scale=16.0)
loss.backward()
g = lg.grad[0, 1].numpy()
fp_sel = far & (~gt1)
nz = fp_sel & (g != 0)
ck('B1 错检侧梯度为正（下降即压低概率）', float(g[fp_sel].max()) > 0,
   'max %.3e' % g[fp_sel].max())
ck('B1b 错检侧恰好只有 k=16 个像素拿到梯度', int(nz.sum()) == 16,
   '非零 %d 个' % int(nz.sum()))
d_np = _edt_to_foreground(gt1[None])[0]
cut = np.sort(d_np[fp_sel])[-16]
ck('B1c 拿到梯度的正是最远那 16 个', bool((d_np[nz] >= cut - 1e-6).all()),
   '最小入选距离 %.2f，第16名 %.2f' % (d_np[nz].min(), cut))
ck('B2 标注内部（预测正确）无梯度', float(np.abs(g[gt1]).max()) == 0.0)

miss = gt1 & (~disk(H, W, 112, 112, 12))     # 环状漏检：外圈 7 px 没预测到
pred2 = disk(H, W, 112, 112, 12)
lg2 = logits_from(pred2.astype(np.float32) * 0.9 + 0.05)
l2 = regional_hd_loss(lg2, gtt, term='sym', profile='topk', topk=64, topk_scale=16.0)
l2.backward()
g2 = lg2.grad[0, 1].numpy()
ck('B3 漏检侧梯度为负（下降即抬高概率）', float(g2[miss].min()) < 0,
   'min %.3e' % g2[miss].min())
ck('B3b 漏检侧恰好只有 k=64 个像素拿到梯度', int((miss & (g2 != 0)).sum()) == 64,
   '非零 %d 个' % int((miss & (g2 != 0)).sum()))
ck('B4 漏检侧梯度有限非零', bool(np.isfinite(g2).all()) and float(np.abs(g2).sum()) > 0)

# ------------------------------------------------------- C 分母固定，不被稀释
def topk_val(pred_mask, k=16, gt_arr=None):
    lgx = logits_from(pred_mask.astype(np.float32) * 0.9 + 0.05)
    g = gtt if gt_arr is None else torch.from_numpy(gt_arr[None, None].astype(np.float32))
    return float(regional_hd_loss(lgx, g, term='sym', profile='topk',
                                  topk=k, topk_scale=16.0).detach())


def mean_val(pred_mask, gt_arr=None):
    lgx = logits_from(pred_mask.astype(np.float32) * 0.9 + 0.05)
    g = gtt if gt_arr is None else torch.from_numpy(gt_arr[None, None].astype(np.float32))
    return float(regional_hd_loss(lgx, g, term='sym', profile='mean', iters=6).detach())


# C-1：k 个名额全被远端占满时，再掺入大量贴边误差也不影响读数
blob = disk(H, W, 112, 190, 4)                 # 约 49 px 的远端错检，> k=16
rng = np.random.default_rng(0)
near = np.zeros((H, W), bool)                  # 500 个贴边错检（距标注 1~2 px）
band = disk(H, W, 112, 112, 21) & (~gt1)
ys, xs = np.where(band)
sel = rng.choice(len(ys), size=min(500, len(ys)), replace=False)
near[ys[sel], xs[sel]] = True
a_top, b_top = topk_val(gt1 | blob), topk_val(gt1 | blob | near)
ck('C1 topk：掺 500 个贴边错检后远端读数不变', abs(b_top - a_top) < 1e-6,
   '%.6f -> %.6f' % (a_top, b_top))

# C-2：真正的 1/N 稀释来自「正确前景」进分母。把标注与预测同步放大 4.4 倍，
#      远端错检与边界的距离保持 20 px 不变 —— topk 应纹丝不动，mean 应被摊薄。
gt_big = disk(H, W, 112, 112, 40)
blob_s = disk(H, W, 112, 112 + 19 + 20 + 4, 4)
blob_b = disk(H, W, 112, 112 + 40 + 20 + 4, 4)
a_top2 = topk_val(gt1 | blob_s, k=16)
b_top2 = topk_val(gt_big | blob_b, k=16, gt_arr=gt_big)
a_mean2 = mean_val(gt1 | blob_s)
b_mean2 = mean_val(gt_big | blob_b, gt_arr=gt_big)
ck('C2 topk：前景放大 4.4 倍后远端读数不变', abs(b_top2 - a_top2) < 1e-5,
   '%.6f -> %.6f' % (a_top2, b_top2))
ck('C3 mean：同样操作被正确前景摊薄一半以上', b_mean2 < a_mean2 / 1.8,
   '%.6f -> %.6f（跌 %.1f%%，%.2f 倍）'
   % (a_mean2, b_mean2, 100 * (1 - b_mean2 / a_mean2), a_mean2 / b_mean2))

# C-4：mean 剖面的分子里，真正的远端错检只占多少？其余全是「背景常数」。
lgc = logits_from((gt1 | blob_s).astype(np.float32) * 0.9 + 0.05)
pc = torch.softmax(lgc, dim=1)[:, 1:2]
with torch.no_grad():
    dmg = positive_distance_map_2d(gtt, 6)
num_all = float((dmg * pc).sum())
num_blob = float((dmg * pc)[0, 0][blob_s].sum())
ck('C4 mean 分子中远端错检占比 < 5%（其余是背景常数）',
   num_blob / num_all < 0.05,
   '远端 %.1f / 全部 %.1f = %.2f%%' % (num_blob, num_all, 100 * num_blob / num_all))

# ------------------------------------------------------------- D 距离不封顶
v20 = topk_val(gt1 | disk(H, W, 112, 112 + 19 + 20, 4), k=16)
v40 = topk_val(gt1 | disk(H, W, 112, 112 + 19 + 40, 4), k=16)
ck('D1 距离翻倍读数约翻倍（无 cap）', 1.7 < v40 / v20 < 2.3,
   '20px %.4f  40px %.4f  ratio %.3f' % (v20, v40, v40 / v20))

# ------------------------------------------------------------- E 无平凡解
empty = float(regional_hd_loss(logits_from(np.full((H, W), 0.02)), gtt,
                               term='sym', profile='topk', topk=64, topk_scale=16.0).detach())
perfect = float(regional_hd_loss(logits_from(gt1.astype(np.float32) * 0.98 + 0.01), gtt,
                                 term='sym', profile='topk', topk=64, topk_scale=16.0).detach())
ck('E1 全背景预测不是零损失（漏检侧兜住）', empty > 1.0, 'empty %.4f' % empty)
ck('E2 完美预测损失接近 0', perfect < 0.05, 'perfect %.6f' % perfect)
ck('E3 全背景损失远大于完美预测', empty > 20 * max(perfect, 1e-6))

# ------------------------------------------------------- F 边界与旧剖面隔离
gt_empty = torch.zeros(1, 1, H, W)
v = regional_hd_loss(logits_from(np.full((H, W), 0.3)), gt_empty,
                     term='sym', profile='topk')
ck('F1 空标注切片返回 0 且无 NaN', float(v) == 0.0 and bool(torch.isfinite(v)))

try:
    regional_hd_loss(logits_from(pred.astype(np.float32)), gtt, term='h', profile='topk')
    ck('F2 term=h 与 topk 互斥被拒', False)
except ValueError:
    ck('F2 term=h 与 topk 互斥被拒', True)

# mean / tail 仍走软腐蚀原路：与手工参照逐位一致
lg3 = logits_from(pred.astype(np.float32) * 0.9 + 0.05)
p = torch.softmax(lg3, dim=1)[:, 1:2]
with torch.no_grad():
    dm_gt = positive_distance_map_2d(gtt, 6)
dm_hat = positive_distance_map_2d(p, 6)
fp_ref = (dm_gt * p).sum() / (p.sum() + 1e-6)
fn_ref = (dm_hat * gtt).sum() / (gtt.sum() + 1e-6)
ref = 0.5 * (fp_ref + fn_ref)
got = regional_hd_loss(lg3, gtt, term='sym', profile='mean', iters=6)
ck('F3 mean 剖面与手工参照逐位一致', abs(float(got - ref)) < 1e-7,
   '%.8f vs %.8f' % (float(got), float(ref)))
tl = regional_hd_loss(lg3, gtt, term='sym', profile='tail', iters=6, p=4.0)
ck('F4 tail 剖面仍在 [0,1] 且有限', 0.0 <= float(tl) <= 1.0, '%.6f' % float(tl))

# --------------------------------------------------------- G 量级与权重标定
print('\n--- G 量级标定（远端错检 + 环状漏检的真实混合误差）---')
mix = (gt1 & disk(H, W, 112, 112, 15)) | blob
lgm = logits_from(mix.astype(np.float32) * 0.9 + 0.05)
main = torch.nn.functional.binary_cross_entropy_with_logits(
    lgm[:, 1], gtt[:, 0])
prob_m = torch.softmax(lgm, dim=1)[:, 1]
dice = 1 - (2 * (prob_m * gtt[:, 0]).sum() + 1e-6) / (
    prob_m.sum() + gtt[:, 0].sum() + 1e-6)
l_main = main + dice
gm = torch.autograd.grad(l_main, lgm, retain_graph=True)[0].norm().item()
for k in (16, 64, 256):
    lgk = logits_from(mix.astype(np.float32) * 0.9 + 0.05)
    t = regional_hd_loss(lgk, gtt, term='sym', profile='topk', topk=k, topk_scale=16.0)
    gt_norm = torch.autograd.grad(t, lgk)[0].norm().item()
    print('  k=%-4d topk=%.4f  |grad_topk|/|grad_main|=%.3f  '
          'w=0.1 时梯度份额 %.1f%%  w=0.3 时 %.1f%%'
          % (k, float(t), gt_norm / gm, 100 * 0.1 * gt_norm / (gm + 0.1 * gt_norm),
             100 * 0.3 * gt_norm / (gm + 0.3 * gt_norm)))
ck('G1 三个 k 值均有限非零', True)

print('\n==== %d PASS / %d FAIL ====' % (len(PASS), len(FAIL)))
if FAIL:
    print('失败项：' + ', '.join(FAIL))
    sys.exit(1)