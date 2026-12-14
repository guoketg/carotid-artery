"""ABL 冒烟：方向目标/边界距离图、梯度、方向头接线、与 FGR-Cross split 同开。

不跑训练；只验证四件事：
1) GT 边界距离图在边界像素为 0、内部为正；
2) active_boundary_loss 能选出预测边界像素，且梯度能回传到方向 logits；
3) --abl 1 确实多挂方向头（参数量精确对齐），forward 返回 'abl'，(B,8,224,224)；
4) 与 --fgr 1 --fgr_cross 1 --fgr_band split 同时打开时，两套输出都在。
"""
import torch

from utils import gt_boundary_distance, active_boundary_loss, abl_predict_targets
from networks.vit_seg_modeling import VisionTransformer as ViT_seg, CONFIGS

torch.manual_seed(1234)

# ---------------- 1) 距离图 ----------------
H = W = 32
label = torch.zeros(1, H, W)
label[:, 10:22, 10:22] = 1.0
dg = gt_boundary_distance(label)
assert tuple(dg.shape) == (1, H, W)
assert abs(float(dg[0, 10, 10])) < 1e-6, 'GT 边界像素的距离应为 0'
assert float(dg[0, 16, 16]) > 0, 'GT 内部到边界应有正距离'
print('1) gt_boundary_distance OK: boundary=%.3f center=%.3f'
      % (float(dg[0, 10, 10]), float(dg[0, 16, 16])))

# ---------------- 2) 方向项与梯度 ----------------
# 预测整体向右偏 2 px：左边界（x=12）应被监督往左（类 2 = (0,-1)）移动
logits = torch.full((1, 2, H, W), -6.0)
pred = torch.zeros(1, H, W, dtype=torch.bool)
pred[:, 10:22, 12:24] = True
logits[:, 1][pred] = 6.0
logits.requires_grad_(True)
dir_logits = (torch.randn(1, 8, H, W) * 0.1).requires_grad_(True)

loss, n_pix, n_smp = active_boundary_loss(logits, dir_logits, label, thr=0.1)
assert torch.isfinite(loss), 'ABL loss 非有限'
assert n_pix > 0 and n_smp > 0, '没有选中任何预测边界像素'
loss.backward()
g = float(dir_logits.grad.abs().sum())
assert g > 0, '方向 logits 没有梯度'

# 方向标签核对：预测框在 GT 右侧/内部，左/右边界中部的目标都应是正左 (类 2)
sel, target, _ = abl_predict_targets(logits.detach(), label, thr=0.1)
assert int(target[0, 15, 12]) == 2, '左边界中部应指向正左 (类 2)，实际 %d' % int(target[0, 15, 12])
assert int(target[0, 15, 23]) == 2, '右边界中部应指向正左 (类 2)，实际 %d' % int(target[0, 15, 23])
# 预测框外侧一圈（如 row 9）应指向下/斜下，即 dy>0 的类 {1,6,7}
outer = torch.zeros_like(sel)
outer[:, 9, 12:24] = True
outer_sel = sel & outer
if bool(outer_sel.any()):
    assert bool(torch.isin(target[outer_sel], torch.tensor([1, 6, 7])).all()), \
        '预测框上外侧应指向下方/斜下方'
# CE 对目标类梯度 = p_target − 1 < 0
g_on = dir_logits.grad.permute(0, 2, 3, 1)[sel]
t_on = target[sel]
g_t = g_on.gather(1, t_on[:, None])[:, 0]
assert bool((g_t < 0).all()), '选中像素在目标类上的梯度不为负（标签接反了）'
print('2) ABL loss OK: n_pix=%d samples=%d loss=%.4f dir_grad=%.3e target=left'
      % (n_pix, n_smp, float(loss.detach()), g))

# 优化方向头若干步，损失应明显下降（验证方向标签可学）
opt = torch.optim.SGD([dir_logits], lr=3.0)
init = float(loss.detach())
for _ in range(100):
    opt.zero_grad()
    l2, _, _ = active_boundary_loss(logits.detach(), dir_logits, label, thr=0.1)
    l2.backward()
    opt.step()
assert float(l2.detach()) < 0.5 * init, '方向项 100 步后未下降（目标/标签可能不对）'
print('   方向项下降: %.4f -> %.4f' % (init, float(l2.detach())))

# 空 GT：应返回 0 且不报错
l0, p0, _ = active_boundary_loss(logits.detach(), dir_logits,
                                 torch.zeros(1, H, W), thr=0.1)
assert float(l0.detach()) == 0.0 and p0 == 0, '空 GT 应跳过 ABL'
print('   空 GT 守卫 OK')

# ---------------- 3) 模型接线与参数量 ----------------
cfg = CONFIGS['R50-ViT-B_16']
cfg.n_classes = 2
cfg.n_skip = 3
cfg.transformer.num_layers = 0
cfg.patches.grid = (14, 14)

m0 = ViT_seg(cfg, img_size=224, num_classes=2)
m1 = ViT_seg(cfg, img_size=224, num_classes=2, abl=True)
p0 = sum(p.numel() for p in m0.parameters())
p1 = sum(p.numel() for p in m1.parameters())
delta = p1 - p0
expected = 16 * 32 * 3 * 3 + 32 * 2 + 32 * 8 + 8
assert delta == expected, 'ABL 方向头参数量 %d != 期望 %d' % (delta, expected)
assert any(k.startswith('abl_head') for k in m1.state_dict()), 'state_dict 缺 abl_head'
x = torch.randn(1, 1, 224, 224)
m1.eval()
with torch.no_grad():
    out = m1(x)
assert isinstance(out, dict) and 'abl' in out, "forward 未返回 'abl'"
assert tuple(out['abl'].shape) == (1, 8, 224, 224), '方向输出形状错误'
assert tuple(out['out'].shape) == (1, 2, 224, 224), '主输出形状错误'
print('3) 方向头接线 OK: +%d params (%.5fM), abl=%s out=%s'
      % (delta, delta / 1e6, tuple(out['abl'].shape), tuple(out['out'].shape)))

# ---------------- 4) 与 FGR-Cross split 同开 ----------------
m2 = ViT_seg(cfg, img_size=224, num_classes=2,
             fgr=True, fgr_mode='whole', fgr_cross=True, fgr_band='split',
             fgr_pos='dec', abl=True)
m2.eval()
with torch.no_grad():
    out2 = m2(x)
assert isinstance(out2, dict) and 'abl' in out2, 'FGR split + ABL 时未返回 abl'
assert any('fgr_all' in k for k in dict(m2.named_modules())), \
    'FGR 模块未挂上（split 配置没生效）'
print('4) FGR-Cross split + ABL 同开 OK: abl=%s out=%s'
      % (tuple(out2['abl'].shape), tuple(out2['out'].shape)))

print('OK')
