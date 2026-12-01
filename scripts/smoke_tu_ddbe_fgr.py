"""CPU 冒烟：完整 TransUNet（--vit_layers 12）上 DDBE(v1, lapf+nolf) / FGR(dec) 能否共存并前向。

2026-11-27：为「TU + DDBE + FGR + RHD」九臂队列做跑前结构确认。全程 CUDA_VISIBLE_DEVICES 置空，
不在卡上起任何进程（当前卡被 boundary 队列占用）。

检查项：
  1. ddbe 单挂（lapf + nolf）能建、能前向，尺寸不变；
  2. fgr 单挂（dec）能建、能前向；
  3. ddbe + fgr 同时开（train.py 明确允许「同点串联 ddbe→fgr」）能建、能前向；
  4. 参数增量：相对纯 TU，DDBE +9.26M 量级、FGR +0.69M 量级（与历史 R50 记录一致）。
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

from networks.vit_seg_modeling import CONFIGS, VisionTransformer


def build(ddbe=0, hf_op="lapf", nolf=0, fgr=0):
    cfg = CONFIGS["R50-ViT-B_16"]
    cfg.n_classes = 2
    cfg.n_skip = 3
    cfg.transformer.num_layers = 12
    cfg.patches.grid = (int(224 / 16), int(224 / 16))
    return VisionTransformer(
        cfg, img_size=224, num_classes=2, zero_head=False,
        ddbe_level=ddbe, ddbe_hf_op=hf_op, ddbe_nolf=nolf, fgr=bool(fgr),
    )


def count(m):
    return sum(p.numel() for p in m.parameters())


def run(tag, **kw):
    torch.manual_seed(1234)
    m = build(**kw).eval()
    x = torch.randn(1, 1, 224, 224)
    with torch.no_grad():
        y = m(x)
    out = y[0] if isinstance(y, (tuple, list)) else y
    print(f"[{tag}] params={count(m):,} out={tuple(out.shape)} finite={bool(torch.isfinite(out).all())}")
    if kw.get("ddbe"):
        d = None
        for name in ("ddbe_all", "ddbe"):
            d = getattr(m.decoder, name, None)
            if d is not None:
                break
        mods = list(d) if isinstance(d, torch.nn.ModuleList) else [d]
        print(f"  ddbe levels={len(mods)} first.full_res={mods[0].full_res} first.nolf={mods[0].nolf}")
    if kw.get("fgr"):
        print(f"  fgr_all={None if m.decoder.fgr_all is None else len(m.decoder.fgr_all)}")
    return count(m)


base = run("TU-base")
ddbe = run("TU-ddbe4-lapf-nolf", ddbe=4, hf_op="lapf", nolf=1)
fgr = run("TU-fgr", fgr=1)
both = run("TU-ddbe4-lapf-nolf+fgr", ddbe=4, hf_op="lapf", nolf=1, fgr=1)

print()
print(f"delta ddbe = {ddbe - base:,}")
print(f"delta fgr  = {fgr - base:,}")
print(f"delta both = {both - base:,}")
