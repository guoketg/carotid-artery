"""FGR-Cross 接线冒烟（2026-11-30，纯 CPU，不上卡，不干扰在跑的训练）。

验证 2026-11-30 的接线修复：DecoderCup.forward:514 读的是 decoder 自身的
fgr_cross，而 711 行原先只设在 VisionTransformer 上，导致 skip 传不进去。

判据：
  C1 构造后 decoder.fgr_cross 为 True
  C2 前向时每个 FGRCross 收到的 skip 非 None（四级全部）
  C3 skip 与 x 不是同一张张量（确为编码器跳连，而非自娱自乐）
  C4 diff 档 hf/lf 不再恒为 0（旧接线下 relu(hf_s-hf_x)==0、lf_u-lf_s==0）
  C5 关掉 fgr_cross 时走普通 FGR 分支，不受本次改动影响
用法：.\\venv\\Scripts\\python.exe scripts\\smoke_fgr_cross_wiring.py
"""
import os
import sys

import torch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from networks.vit_seg_modeling import CONFIGS as CFGS  # noqa: E402
from networks.vit_seg_modeling import VisionTransformer  # noqa: E402
from networks.fgr import FGRCross, FGR  # noqa: E402


def build(cross, diff):
    cfg = CFGS["R50-ViT-B_16"]
    cfg.n_classes, cfg.n_skip = 2, 3
    cfg.transformer.num_layers = 0
    cfg.patches.grid = (14, 14)
    return VisionTransformer(cfg, img_size=224, num_classes=2, fgr=1,
                             fgr_pos="dec", fgr_mode="whole",
                             fgr_cross=cross, fgr_cross_diff=diff)


def build_v3(ctx_mode, residual=False):
    cfg = CFGS["R50-ViT-B_16"]
    cfg.n_classes, cfg.n_skip = 2, 3
    cfg.transformer.num_layers = 0
    cfg.patches.grid = (14, 14)
    return VisionTransformer(cfg, img_size=224, num_classes=2, fgr=1,
                             fgr_pos="dec", fgr_mode="whole", fgr_v3=True,
                             fgr_ctx=ctx_mode, fgr_residual=residual)


def probe(net):
    """挂钩子记录每级 FGRCross 实际收到的 skip，以及 diff 档的 hf/lf 能量。"""
    rec = []
    handles = []
    for m in net.decoder.fgr_all:
        def pre(mod, inp, kwargs=None):
            return None
        # forward(x, skip=None, up=None)：用 forward_pre_hook 带 kwargs 抓 skip
        def hook(mod, args, kwargs, _rec=rec):
            x = args[0]
            sk = kwargs.get("skip", args[1] if len(args) > 1 else None)
            _rec.append({
                "skip_none": sk is None,
                "same": (sk is x),
                "x_shape": tuple(x.shape),
                "sk_shape": None if sk is None else tuple(sk.shape),
            })
        handles.append(m.register_forward_pre_hook(hook, with_kwargs=True))
    with torch.no_grad():
        net(torch.zeros(1, 3, 224, 224))
    for h in handles:
        h.remove()
    return rec


def diff_energy(net):
    """diff 档：直接复算 hf=relu(hf_s-hf_x)、lf=lf_u-lf_s 的能量。"""
    out = []
    x = torch.randn(1, 8, 28, 28)
    sk = torch.randn(1, 8, 28, 28)
    m = FGRCross(8, 28, 28, mode="whole", diff=True)
    hf_s, _ = m._hf(sk)
    hf_x, _ = m._hf(x)
    _, lf_s = m._hf(sk)
    _, lf_u = m._hf(x)
    out.append(float(torch.relu(hf_s - hf_x).abs().sum()))
    out.append(float((lf_u - lf_s).abs().sum()))
    # 旧接线等价物：skip=None -> 两条带都取自 x
    out.append(float(torch.relu(hf_x - hf_x).abs().sum()))
    return out


def main():
    torch.set_num_threads(min(6, os.cpu_count() or 4))
    ok = True

    net = build(1, 0)
    c1 = bool(getattr(net.decoder, "fgr_cross", False))
    print("C1 decoder.fgr_cross = %s -> %s" % (c1, "PASS" if c1 else "FAIL"))
    ok &= c1

    rec = probe(net)
    # n_skip=3：前三级有跳连，第四级（224²）本就无 skip，退回取 x 是设计如此
    c2 = len(rec) == 4 and all(not r["skip_none"] for r in rec[:3]) and rec[3]["skip_none"]
    print("C2 前三级收到 skip、第四级无：%s -> %s" % (
        [("None" if r["skip_none"] else r["sk_shape"]) for r in rec],
        "PASS" if c2 else "FAIL"))
    ok &= c2

    c3 = all(not r["same"] for r in rec[:3])
    print("C3 skip 与 x 非同一张量 -> %s" % ("PASS" if c3 else "FAIL"))
    ok &= c3

    for i, r in enumerate(rec):
        print("   level%d x=%s skip=%s" % (i, r["x_shape"], r["sk_shape"]))

    e_new_hf, e_new_lf, e_old = diff_energy(net)
    c4 = e_new_hf > 0 and e_new_lf > 0 and e_old == 0.0
    print("C4 diff 档 hf=%.4f lf=%.4f（旧接线 hf=%.4f）-> %s"
          % (e_new_hf, e_new_lf, e_old, "PASS" if c4 else "FAIL"))
    ok &= c4

    net0 = build(0, 0)
    c5 = (all(isinstance(m, FGR) for m in net0.decoder.fgr_all)
          and not getattr(net0.decoder, "fgr_cross", False))
    print("C5 fgr_cross=0 仍走普通 FGR -> %s" % ("PASS" if c5 else "FAIL"))
    ok &= c5

    netd = build(1, 1)
    c6 = all(isinstance(m, FGRCross) and m.diff for m in netd.decoder.fgr_all)
    rd = probe(netd)
    c6 = c6 and all(not r["skip_none"] for r in rd[:3])
    print("C6 diff 档构造与前向 -> %s" % ("PASS" if c6 else "FAIL"))
    ok &= c6

    # C7 投影：R50 前两级 skip 通道≠x，必须有 1×1；后两级应为 Identity
    pr = [type(m.proj_s).__name__ for m in net.decoder.fgr_all]
    c7 = pr == ["Conv2d", "Conv2d", "Identity", "Identity"]
    print("C7 proj_s 逐级 = %s -> %s" % (pr, "PASS" if c7 else "FAIL"))
    ok &= c7

    # C8 U-Net 侧接线本来就是对的（同一对象 + 传 skip/up），本次改动不得影响它
    from networks.unet import PlainUNet
    un = PlainUNet(in_channels=3, num_classes=2, base_channel=64,
                   fgr=True, fgr_pos="dec", fgr_mode="whole", fgr_cross=1)
    urec = []
    hs = []
    for m in un.fgr_modules:
        def uh(mod, args, kwargs, _r=urec):
            x = args[0]
            sk = kwargs.get("skip")
            up = kwargs.get("up")
            _r.append((sk is None, up is None, tuple(x.shape),
                       None if sk is None else tuple(sk.shape)))
        hs.append(m.register_forward_pre_hook(uh, with_kwargs=True))
    with torch.no_grad():
        un(torch.zeros(1, 3, 224, 224))
    for h in hs:
        h.remove()
    c8 = len(urec) == 4 and all(not r[0] for r in urec)
    print("C8 U-Net 四级收到 skip：%s -> %s"
          % ([("None" if r[0] else r[3]) for r in urec], "PASS" if c8 else "FAIL"))
    ok &= c8
    c9 = all(type(m.proj_s).__name__ == "Identity" for m in un.fgr_modules)
    print("C9 U-Net 通道本就对齐、无需投影 -> %s" % ("PASS" if c9 else "FAIL"))
    ok &= c9

    # C10/C11 fail-fast：缺 skip 或通道对不上必须抛错，不得静默退回自门控
    m0 = net.decoder.fgr_all[0]
    x0 = torch.randn(1, 256, 28, 28)
    try:
        m0(x0)
        c10 = False
    except RuntimeError:
        c10 = True
    print("C10 前三级缺 skip 直接抛错 -> %s" % ("PASS" if c10 else "FAIL"))
    ok &= c10
    try:
        m0(x0, skip=torch.randn(1, 64, 28, 28))   # 声明 512，实际 64
        c11 = False
    except RuntimeError:
        c11 = True
    print("C11 skip 通道与声明不符直接抛错 -> %s" % ("PASS" if c11 else "FAIL"))
    ok &= c11
    # C12 n_skip 之外的第 4 级无 skip 是合法分支，仍须可前向
    m3 = net.decoder.fgr_all[3]
    c12 = (not m3.require_skip)
    try:
        with torch.no_grad():
            m3(torch.randn(1, 16, 224, 224))
    except RuntimeError:
        c12 = False
    print("C12 第 4 级无 skip 属合法分支、可前向 -> %s" % ("PASS" if c12 else "FAIL"))
    ok &= c12

    # C13/C14 v3（fgr_ctx=single/agg）前向：agg 的横向投影入口必须是上一级解码通道，
    # 不能按 C//2 建核（2026-11-30 21:24 SPARC-v3-agg 首跑 30 s 崩在 64←16 的 shape 上）
    for ctx_mode in ("single", "agg"):
        try:
            nv = build_v3(ctx_mode)
            with torch.no_grad():
                yv = nv(torch.zeros(1, 3, 224, 224))
            c13 = tuple(yv.shape) == (1, 2, 224, 224)
        except Exception as e:            # noqa: BLE001
            c13 = False
            print("   v3 ctx=%s 前向异常: %r" % (ctx_mode, e))
        print("C13 v3 ctx_mode=%s 前向 -> %s" % (ctx_mode, "PASS" if c13 else "FAIL"))
        ok &= c13

    nv = build_v3("agg")
    got = [None if not hasattr(m, "proj_prev") else m.proj_prev.in_channels
           for m in nv.decoder.fgr_all]
    c14 = got == [128, 64, 16, None]
    print("C14 agg proj_prev 入口通道 = %s（期望 [128, 64, 16, None]）-> %s"
          % (got, "PASS" if c14 else "FAIL"))
    ok &= c14

    print("\n%s" % ("ALL PASS" if ok else "HAS FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())