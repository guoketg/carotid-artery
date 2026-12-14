"""topk 的梯度集中度探针（2026-11-30，零训练）。

回答两个问题：
  1) 「最远端产生很大梯度」是不是真问题？看梯度能量在距离上的分布：
     top-1 / top-8 像素占 ||g||^2 的比例，以及最远/最近入选像素的 per-pixel 梯度比。
  2) 换距离→权重的形状（linear / sqrt / log / cap / unit）能否降低集中度，
     代价是 rho 掉多少（rho 决定同样份额下 w 要放大多少）。

用法：
  .\\venv\\Scripts\\python.exe scripts\\probe_topk_grad.py --batches 8 --subset Zhongnan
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
from utils import _edt_to_foreground, regional_hd_loss

MODEL_DIR = r"E:\mkl\code\python_code\model\TU_Carotid224"
SNAPS = {
    "Zhongnan": ("TU_pretrain_R50-ViT-B_16_skip3_vitL0_epo100_bs8_lr0.0001_224_s42_"
                 "Zhongnan_lbcedicesum_a0rec_adamw_clip1"),
    "SPARC": ("TU_pretrain_R50-ViT-B_16_skip3_vitL0_epo100_bs8_lr0.0001_224_s42_"
              "SPARC_lbcedicesum_a0rec_adamw_clip1"),
}
LIST_DIR = os.path.join(BASE_DIR, "lists", "lists_official")


def build():
    cfg = CONFIGS_ViT_seg["R50-ViT-B_16"]
    cfg.n_classes, cfg.n_skip = 2, 3
    cfg.transformer.num_layers = 0
    cfg.patches.grid = (14, 14)
    return ViT_seg(cfg, img_size=224, num_classes=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=r"E:\mkl\code\datasets\Carotid2D")
    p.add_argument("--subset", default="Zhongnan", choices=list(SNAPS))
    p.add_argument("--batches", type=int, default=8)
    p.add_argument("--bs", type=int, default=4)
    p.add_argument("--k", type=int, default=64)
    p.add_argument("--scale", type=float, default=16.0)
    args = p.parse_args()
    torch.set_num_threads(min(6, os.cpu_count() or 4))

    ck = os.path.join(MODEL_DIR, SNAPS[args.subset], "best_model.pth")
    net = build()
    net.load_state_dict({k.replace("module.", ""): v
                         for k, v in torch.load(ck, map_location="cpu").items()})
    net.eval()
    ds = CarotidDataset(root=args.root,
                        list_file=os.path.join(LIST_DIR, args.subset, "train.txt"),
                        split="train", img_size=224, augment=True)
    loader = DataLoader(ds, batch_size=args.bs, shuffle=False, num_workers=0)

    shapes = ["linear", "sqrt", "log", "cap", "unit"]
    acc = {s: [] for s in shapes}
    for bi, batch in enumerate(loader):
        if bi >= args.batches:
            break
        img, lab = batch["image"], batch["label"]
        with torch.no_grad():
            out = net(img)
        out = out["out"] if isinstance(out, dict) else out
        out = out[0] if isinstance(out, (tuple, list)) else out

        base = out.detach().clone().requires_grad_(True)
        g_main = torch.autograd.grad(bce_dice_sum_parts(base, lab)[0], base)[0]
        nm = float(g_main.norm())

        for s in shapes:
            t = out.detach().clone().requires_grad_(True)
            lv = regional_hd_loss(t, lab, term="sym", profile="topk", topk=args.k,
                                  topk_scale=args.scale, topk_shape=s)
            gv = torch.autograd.grad(lv, t)[0]
            # 只看前景通道，逐像素梯度幅值
            gp = gv[:, 1].abs().reshape(-1)
            nz = gp[gp > 0]
            e = (nz ** 2)
            srt = torch.sort(e, descending=True).values
            tot = float(srt.sum()) + 1e-30
            top1 = float(srt[:1].sum()) / tot
            top8 = float(srt[:8].sum()) / tot
            ratio = float(nz.max() / nz.min()) if len(nz) > 1 else 1.0
            acc[s].append((float(lv), float(gv.norm()) / (nm + 1e-12),
                           top1, top8, ratio, float(nz.max())))

    print("\n## %s，k=%d，%d 批 × bs%d" % (args.subset, args.k, args.batches, args.bs))
    print("%-8s %8s %8s %8s %8s %10s %11s" %
          ("shape", "L_term", "rho", "top1占比", "top8占比", "最远/最近", "max|g|"))
    for s in shapes:
        a = np.array(acc[s]).mean(axis=0)
        print("%-8s %8.4f %8.3f %7.1f%% %7.1f%% %10.1f %11.2e"
              % (s, a[0], a[1], 100 * a[2], 100 * a[3], a[4], a[5]))
    print("\n同样占 20%% 梯度份额所需的 w：")
    for s in shapes:
        rho = float(np.array(acc[s]).mean(axis=0)[1])
        print("  %-8s w = %.5f" % (s, 0.20 / max(rho, 1e-12)))


if __name__ == "__main__":
    main()