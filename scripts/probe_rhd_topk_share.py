"""RHD topk 剖面的权重探针（2026-11-30，只前向 + 对 logits 求导，不训练）。

沿用 §10.3 / probe_rhdcvar_share.py 的口径：rho = ‖g_term‖/‖g_main‖，
梯度份额 = w·rho/(1+w·rho)。在 A0 基线 checkpoint 上测真实切片的 rho，再反解 w。

同时报 cos(g_term, g_main)：cos 高说明该项与 BCE+Dice 方向重合（冗余项），
cos 低才说明它提供了主损失没有的方向。这是判断「是否只是换个权重的 CE」的关键。

用法：
  .\\venv\\Scripts\\python.exe scripts\\probe_rhd_topk_share.py --batches 8 --device cpu
"""
import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from datasets.dataset_carotid import CarotidDataset
from networks.vit_seg_modeling import CONFIGS as CONFIGS_ViT_seg
from networks.vit_seg_modeling import VisionTransformer as ViT_seg
from trainer import bce_dice_sum_parts
from utils import regional_hd_loss

MODEL_DIR = r"E:\mkl\code\python_code\model\TU_Carotid224"
SNAPS = {
    "Zhongnan": ("TU_pretrain_R50-ViT-B_16_skip3_vitL0_epo100_bs8_lr0.0001_224_s42_"
                 "Zhongnan_lbcedicesum_a0rec_adamw_clip1"),
    "SPARC": ("TU_pretrain_R50-ViT-B_16_skip3_vitL0_epo100_bs8_lr0.0001_224_s42_"
              "SPARC_lbcedicesum_a0rec_adamw_clip1"),
}
LIST_DIR = os.path.join(BASE_DIR, "lists", "lists_official")


def build(vit_layers=0, img_size=224, num_classes=2):
    cfg = CONFIGS_ViT_seg["R50-ViT-B_16"]
    cfg.n_classes = num_classes
    cfg.n_skip = 3
    cfg.transformer.num_layers = vit_layers
    cfg.patches.grid = (img_size // 16, img_size // 16)
    return ViT_seg(cfg, img_size=img_size, num_classes=num_classes)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=r"E:\mkl\code\datasets\Carotid2D")
    p.add_argument("--subset", default="Zhongnan", choices=list(SNAPS))
    p.add_argument("--batches", type=int, default=8)
    p.add_argument("--bs", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--scale", type=float, default=16.0)
    args = p.parse_args()
    torch.set_num_threads(min(6, os.cpu_count() or 4))
    dev = torch.device(args.device)

    ck = os.path.join(MODEL_DIR, SNAPS[args.subset], "best_model.pth")
    if not os.path.exists(ck):
        ck = os.path.join(MODEL_DIR, SNAPS[args.subset], "epoch_99.pth")
    net = build()
    state = {k.replace("module.", ""): v
             for k, v in torch.load(ck, map_location="cpu").items()}
    net.load_state_dict(state)
    net = net.to(dev).eval()

    ds = CarotidDataset(root=args.root,
                        list_file=os.path.join(LIST_DIR, args.subset, "train.txt"),
                        split="train", img_size=224, augment=True)
    loader = DataLoader(ds, batch_size=args.bs, shuffle=False, num_workers=0)

    variants = [("mean_I2", dict(profile="mean", iters=2)),
                ("mean_I6", dict(profile="mean", iters=6)),
                ("tail_I6p4", dict(profile="tail", iters=6, p=4.0))]
    for k in (16, 64, 256):
        variants.append(("topk_k%d" % k,
                         dict(profile="topk", topk=k, topk_scale=args.scale)))

    acc = {n: [] for n, _ in variants}
    mains = []
    for bi, batch in enumerate(loader):
        if bi >= args.batches:
            break
        img, lab = batch["image"].to(dev), batch["label"].to(dev)
        with torch.no_grad():
            out = net(img)
        out = out["out"] if isinstance(out, dict) else out
        out = out[0] if isinstance(out, (tuple, list)) else out

        base = out.detach().clone().requires_grad_(True)
        l_main = bce_dice_sum_parts(base, lab)[0]
        g_main = torch.autograd.grad(l_main, base)[0]
        mains.append(float(l_main.detach()))

        line = ["batch %d  L_main %.4f" % (bi, float(l_main))]
        for name, kw in variants:
            t = out.detach().clone().requires_grad_(True)
            lv = regional_hd_loss(t, lab, term="sym", **kw)
            gv = torch.autograd.grad(lv, t)[0]
            rho = float(gv.norm() / (g_main.norm() + 1e-12))
            cos = float(torch.nn.functional.cosine_similarity(
                gv.flatten(), g_main.flatten(), dim=0))
            acc[name].append((float(lv), rho, cos))
            line.append("%s L%.4f rho%.3f cos%+.3f" % (name, float(lv), rho, cos))
        print("  |  ".join(line))

    print("\n## 平均（%d 批 × bs%d，%s）" % (args.batches, args.bs, ck))
    print("L_main = %.4f" % float(np.mean(mains)))
    print("%-12s %9s %9s %9s   %s" % ("变体", "L_term", "rho", "cos", "各目标份额所需 w"))
    for name, _ in variants:
        a = np.array(acc[name]).mean(axis=0)
        ws = "  ".join("%2.0f%%→%.4f" % (s * 100, s / max(a[1], 1e-12))
                       for s in (0.10, 0.24, 0.40))
        print("%-12s %9.4f %9.4f %+9.3f   %s" % (name, a[0], a[1], a[2], ws))
    print("\n参照：旧 RHD 臂用 w=0.5（mean 剖面），rhdcvar 用 w_in=0.65 / w_far=0.07。")


if __name__ == "__main__":
    main()