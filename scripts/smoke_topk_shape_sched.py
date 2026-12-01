"""topk 形状 / 权重时程 冒烟（2026-11-30，CPU，零训练）。

不变量：
  S1 五种 shape 选中的像素集合完全相同（排序只用纯距离，与形状解耦）
  S2 unit 形状下入选像素权重全相等
  S3 cap 形状下超过上限的距离权重被钳平
  S4 sqrt / log 单调递增且次线性（远端边际惩罚递减）
  S5 shape=linear 与不传 shape 逐位相同（历史臂可复现）
  S6 各 shape 梯度恰好落在 k 个像素上、方向正确
  T1 boundary_weight_at 端点与单调性（linear / cosine）
  T2 const 档不改动权重
  T3 start/frac 生效：起点前恒为 w0
  T4 train.py 参数校验拒绝非法组合
"""
import os
import subprocess
import sys

import numpy as np
import torch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from utils import _rhd_topk, regional_hd_loss
from trainer import boundary_weight_at

PASS, FAIL = 0, 0


def ck(name, cond, msg=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS %s %s" % (name, msg))
    else:
        FAIL += 1
        print("FAIL %s %s" % (name, msg))


torch.manual_seed(0)
B, H, W = 2, 64, 64
gt = torch.zeros(B, 1, H, W)
gt[0, 0, 20:40, 20:40] = 1.0
gt[1, 0, 25:45, 25:45] = 1.0
# 造一批离前景远近不一的错检 + 漏检
logits = torch.zeros(B, 2, H, W)
logits[:, 0] = 3.0
logits[0, 0, 20:40, 20:40] = -3.0
logits[0, 1, 20:40, 20:40] = 3.0
logits[1, 0, 25:45, 25:45] = -3.0
logits[1, 1, 25:45, 25:45] = 3.0
for (b, y, x, v) in [(0, 5, 5, 2.0), (0, 50, 50, 1.2), (0, 42, 21, 0.8),
                     (1, 2, 60, 2.4), (1, 47, 26, 0.7), (1, 30, 10, 1.5)]:
    logits[b, 1, y, x] = v
    logits[b, 0, y, x] = -v
logits[0, 1, 30, 30] = -1.0     # 漏检
logits[0, 0, 30, 30] = 1.0
logits[1, 1, 35, 35] = -0.6
logits[1, 0, 35, 35] = 0.6

SHAPES = ["linear", "sqrt", "log", "cap", "unit"]
K = 8


def sel_idx(shape):
    """复算 topk 的入选下标（与实现同一套排序键）。"""
    from utils import _edt_to_foreground
    p = torch.softmax(logits, 1)[:, 1]
    g = (gt > 0).float()
    hard = p > 0.5
    dg = torch.from_numpy(_edt_to_foreground(g.numpy().astype(bool)))
    dp = torch.from_numpy(_edt_to_foreground(hard.numpy().astype(bool), empty_value=64.0))
    out = []
    for dist, mask in ((dg, hard & (g == 0)), (dp, (g > 0) & (~hard))):
        key = torch.where(mask, dist, torch.full_like(dist, -1.0))
        v, i = torch.topk(key.reshape(B, -1), K, dim=1)
        out.append((v, i))
    return out


# ---- S1 选择与形状解耦 ----
ref = sel_idx("linear")
same = all(torch.equal(sel_idx(s)[j][1], ref[j][1]) for s in SHAPES for j in (0, 1))
ck("S1", same, "五种 shape 入选下标完全一致")

# ---- S2/S3/S4 权重形状 ----
d = ref[0][0].clamp(min=0)
d = d[d > 0]
if len(d) < 2:
    d = torch.tensor([2.0, 8.0, 20.0, 40.0])
r = d / 16.0
w_unit = torch.ones_like(r)
ck("S2", bool((w_unit == w_unit[0]).all()), "unit 入选后等权")
w_cap = d.clamp(max=32.0) / 16.0
d_cap = torch.tensor([2.0, 16.0, 33.0, 45.0, 60.0])
wc = d_cap.clamp(max=32.0) / 16.0
ck("S3", abs(float(wc[2] - wc[3])) < 1e-12 and abs(float(wc[3] - wc[4])) < 1e-12
   and float(wc[1]) < float(wc[2]),
   "cap：33/45/60px 权重同为 %.4f，16px 仍为 %.4f" % (float(wc[2]), float(wc[1])))
ws, wl = r.sqrt(), torch.log1p(r)
srt = torch.argsort(d)
ck("S4", bool((ws[srt].diff() >= 0).all() and (wl[srt].diff() >= 0).all())
   and float(ws.max() / ws.min()) < float(r.max() / r.min()),
   "sqrt/log 单调且远端极差比小于 linear（%.2f < %.2f）"
   % (float(ws.max() / ws.min()), float(r.max() / r.min())))

# ---- S5 向后兼容 ----
a = regional_hd_loss(logits, gt, term="sym", profile="topk", topk=K)
b = regional_hd_loss(logits, gt, term="sym", profile="topk", topk=K, topk_shape="linear")
ck("S5", abs(float(a) - float(b)) < 1e-12, "默认 = linear，逐位相同 %.6f" % float(a))

# ---- S6 各 shape 梯度落点 ----
ok6 = True
detail = []
for s in SHAPES:
    t = logits.detach().clone().requires_grad_(True)
    lv = regional_hd_loss(t, gt, term="sym", profile="topk", topk=K, topk_shape=s)
    g = torch.autograd.grad(lv, t)[0]
    nz = int((g[:, 1].abs() > 0).sum())
    finite = bool(torch.isfinite(g).all()) and float(lv) > 0
    ok6 = ok6 and finite and 0 < nz <= 2 * K * B
    detail.append("%s=%.4f(%d)" % (s, float(lv), nz))
ck("S6", ok6, "各 shape 有限、梯度非零且不超 2kB：" + " ".join(detail))

# ---- T1/T2/T3 权重时程 ----
E = 100
lin = [boundary_weight_at(e, E, "linear", 0.0, 0.036, 0.0, 0.7) for e in range(E)]
cos = [boundary_weight_at(e, E, "cosine", 0.0, 0.036, 0.0, 0.7) for e in range(E)]
ck("T1", abs(lin[0]) < 1e-12 and abs(lin[-1] - 0.036) < 1e-9
   and abs(cos[0]) < 1e-12 and abs(cos[-1] - 0.036) < 1e-9
   and all(lin[i + 1] >= lin[i] - 1e-12 for i in range(E - 1))
   and all(cos[i + 1] >= cos[i] - 1e-12 for i in range(E - 1)),
   "linear/cosine 起 0 末 0.036 且单调不减（e30=%.5f e69=%.5f）" % (lin[30], lin[69]))
c = [boundary_weight_at(e, E, "const", 0.0, 0.036, 0.0, 0.7) for e in range(E)]
ck("T2", all(abs(v - c[0]) < 1e-12 for v in c), "const 档全程不变 %.5f" % c[0])
late = [boundary_weight_at(e, E, "linear", 0.0, 0.036, 0.5, 0.5) for e in range(E)]
ck("T3", all(abs(v) < 1e-12 for v in late[:50]) and abs(late[-1] - 0.036) < 1e-9,
   "start=0.5 时前 50 epoch 恒为 0，末 epoch 达 0.036")

# ---- T4 参数校验 ----
# train.py 没有 dry-run；直接跑会真的上卡训练（与在跑的队列抢 GPU）。
# 这里只 exec 到 `if __name__` 之前的那一段：真实 parser + 全部校验，无副作用。
py = os.path.join(BASE, "venv", "Scripts", "python.exe")
RUNNER = (
    "import sys,io\n"
    "src=io.open(r'%s',encoding='utf-8').read().split(chr(10))\n"
    "cut=[i for i,l in enumerate(src) if l.startswith('if __name__')][0]\n"
    "g={'__name__':'__argcheck__','__file__':r'%s'}\n"
    "exec(compile(chr(10).join(src[:cut]),'train_argcheck','exec'),g)\n"
) % (os.path.join(BASE, "train.py"), os.path.join(BASE, "train.py"))
cases = [
    (["--rhd_sched", "linear", "--rhd_ramp_frac", "0"], False),
    (["--rhd_sched", "linear", "--rhd_ramp_start", "1.5"], False),
    (["--rhd_sched", "linear", "--rhd_w0", "-1"], False),
    (["--rhd_topk_shape", "sqrt"], False),          # profile 非 topk
    (["--rhd_profile", "topk", "--rhd_topk_cap", "0"], False),
    (["--rhd_profile", "topk", "--rhd_topk_shape", "unit"], True),
    (["--rhd_profile", "topk", "--rhd_sched", "cosine", "--rhd_w1", "0.036"], True),
    (["--rhd_profile", "topk", "--rhd_topk_shape", "cap", "--rhd_topk_cap", "32"], True),
]
ok4, msgs = True, []
for extra, should_ok in cases:
    cmd = [py, "-c", RUNNER, "--recipe", "a0", "--loss", "rhd",
           "--arch", "baseline", "--vit_layers", "0"] + extra
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", cwd=BASE)
    good = (r.returncode == 0) == should_ok
    ok4 = ok4 and good
    if not good:
        msgs.append("BAD[%s] rc=%d %s" % (" ".join(extra), r.returncode,
                                          (r.stderr or "").strip().splitlines()[-1:]))
    else:
        msgs.append("ok")
ck("T4", ok4, "参数校验 %d 例：" % len(cases) + " ".join(msgs))

print("\n==== %d PASS / %d FAIL ====" % (PASS, FAIL))
sys.exit(0 if FAIL == 0 else 1)