# FGR-Cross v3 冒烟（2026-11-30，CPU，不占卡）。
# 检查项：
#  1 同 seed 基础权重对齐：挂 v3 与不挂模块，非 fgr_modules 键逐位相等（RNG 纪律）
#  2 residual 档恒等起步：第 0 步输出与基线逐位相等（plain + res 两宿主）
#  3 replace 档非恒等但有限，且全部 v3 参数有梯度（无零核、无冻死）
#  4 agg 比 single 每级多 C²/2（横向投影），参数量差符合公式
#  5 gate_m=0 参数量差 = 2*sum(C^2)（恰好两枚投影核）
#  6 agg 前向确实不等于 single（级联接上了，不是死开关）
# 用法：venv\Scripts\python.exe scripts\smoke_fgr_v3.py
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from networks.unet import PlainUNet, UNet  # noqa: E402
from networks.fgr import FGRCrossV3  # noqa: E402

FAIL = []


def check(name, ok):
    print("[%s] %s" % ("PASS" if ok else "FAIL", name))
    if not ok:
        FAIL.append(name)


def build(cls, seed, *args, **kw):
    torch.manual_seed(seed)
    return cls(*args, **kw)


def _is_mod(k):
    return k.startswith("fgr_modules") or "fgr_all" in k


def base_equal(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    keys = [k for k in sa if not _is_mod(k)]
    if set(keys) != set(k for k in sb if not _is_mod(k)):
        return False
    return all(torch.equal(sa[k], sb[k]) for k in keys)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def v3_params(m):
    return sum(p.numel() for n, p in m.named_parameters() if n.startswith("fgr_modules"))


def main():
    torch.manual_seed(0)
    x = torch.randn(1, 1, 224, 224)

    # --- PlainUNet ---
    base = build(PlainUNet, 42)
    v3r = build(PlainUNet, 42, fgr=True, fgr_v3=True, fgr_residual=True)
    v3 = build(PlainUNet, 42, fgr=True, fgr_v3=True)
    v3a = build(PlainUNet, 42, fgr=True, fgr_v3=True, fgr_ctx="agg")
    v3nm = build(PlainUNet, 42, fgr=True, fgr_v3=True, fgr_gate_m=False)

    check("plain 基础权重对齐", base_equal(base, v3))
    with torch.no_grad():
        yb, yr, yv, ya = base(x), v3r(x), v3(x), v3a(x)
    check("plain residual 恒等起步", torch.equal(yb, yr))
    check("plain replace 非恒等", not torch.equal(yb, yv))
    check("plain replace 有限", torch.isfinite(yv).all().item())
    check("plain 输出形状", tuple(yv.shape) == (1, 2, 224, 224))
    check("plain agg!=single 前向", not torch.equal(yv, ya))
    dec_cs = (512, 256, 128, 64)
    check("plain agg 参数量差=sum(C^2/2)",
          v3_params(v3a) - v3_params(v3) == sum(c * c // 2 for c in dec_cs))
    check("plain gate_m 参数量差=2*sum(C^2)",
          v3_params(v3) - v3_params(v3nm) == 2 * sum(c * c for c in dec_cs))

    yv = v3(x)  # 带梯度重算，供反传检查
    yv.sum().backward()
    grads = [(n, p) for n, p in v3.named_parameters() if n.startswith("fgr_modules")]
    check("plain replace 全参数有梯度",
          all(p.grad is not None for _, p in grads))
    check("plain replace 梯度非全零",
          any(p.grad is not None and p.grad.abs().sum() > 0 for _, p in grads))

    # --- 残差版 UNet ---
    baser = build(UNet, 42)
    v3rr = build(UNet, 42, fgr=True, fgr_v3=True, fgr_residual=True)
    check("res 基础权重对齐", base_equal(baser, v3rr))
    with torch.no_grad():
        check("res residual 恒等起步", torch.equal(baser(x), v3rr(x)))
    v3res = build(UNet, 42, fgr=True, fgr_v3=True)
    with torch.no_grad():
        yres = v3res(x)
    check("res replace 有限", torch.isfinite(yres).all().item())

    # --- R50+DecoderCup（验证网格宿主，直接测解码器接线）---
    from networks.vit_seg_modeling import DecoderCup
    from networks.vit_seg_configs import get_r50_b16_config
    cfg = get_r50_b16_config()

    def mk_r50(v3, residual):
        torch.manual_seed(42)
        d = DecoderCup(cfg)
        if v3:
            d.fgr_v3 = True
            deep = (512, cfg.skip_channels[0], cfg.skip_channels[1], cfg.skip_channels[2])
            sks = (cfg.skip_channels[0], cfg.skip_channels[1], cfg.skip_channels[2],
                   cfg.decoder_channels[3])
            d.fgr_all = torch.nn.ModuleList(
                [FGRCrossV3(c, dd, s, s, residual=residual, skip_channels=sk)
                 for c, dd, s, sk in zip(cfg.decoder_channels, deep, (28, 56, 112, 224), sks)])
        return d

    hs = torch.randn(1, 196, 768)
    feats = [torch.randn(1, 512, 28, 28), torch.randn(1, 256, 56, 56),
             torch.randn(1, 64, 112, 112)]
    db, dr, dv = mk_r50(False, False), mk_r50(True, True), mk_r50(True, False)
    check("r50 基础权重对齐", base_equal(db, dr))
    with torch.no_grad():
        yb, yr, yv = db(hs, feats), dr(hs, feats), dv(hs, feats)
    check("r50 residual 恒等起步", torch.equal(yb, yr))
    check("r50 replace 有限", torch.isfinite(yv).all().item())
    check("r50 输出形状", tuple(yv.shape) == (1, 16, 224, 224))

    print("v3 replace 每级参数量（plain）:", v3_params(v3))
    if FAIL:
        print("SMOKE FAIL: %d 项" % len(FAIL))
        sys.exit(1)
    print("SMOKE ALL PASS")


if __name__ == "__main__":
    main()