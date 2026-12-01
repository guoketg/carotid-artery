"""rhdcvar 的权重探针（2026-11-29，只前向 + 对 logits 求导，不训练）。

为什么需要它：`--loss rhdcvar` 把两项按距离轴分工，但各自「训练末期能占多大梯度份额」
取决于 checkpoint 上的实际量级。沿用 §10.3 的方法（rho = ‖g_term‖/‖g_main‖，份额 = w·rho），
在 A0 的 R50×Zhongnan 基线 checkpoint 上测 rho，再反解 w，使两项各占约 24%。

用法：
  .\\venv\\Scripts\\python.exe scripts\\probe_rhdcvar_share.py --batches 6 --device cpu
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
from utils import cvar_distance_tail_loss, regional_hd_loss

MODEL_DIR = r"E:\mkl\code\python_code\model\TU_Carotid224"
SNAP = ("TU_pretrain_R50-ViT-B_16_skip3_vitL0_epo100_bs8_lr0.0001_224_s42_"
        "Zhongnan_lbcedicesum_a0rec_adamw_clip1")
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
    p.add_argument("--batches", type=int, default=6)
    p.add_argument("--bs", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--iters", type=int, default=16)
    p.add_argument("--q", type=float, default=0.02)
    p.add_argument("--share", type=float, default=0.24, help="每项目标梯度份额")
    args = p.parse_args()
    torch.set_num_threads(min(6, os.cpu_count() or 4))
    dev = torch.device(args.device)

    ck = os.path.join(MODEL_DIR, SNAP, "best_model.pth")
    if not os.path.exists(ck):
        ck = os.path.join(MODEL_DIR, SNAP, "epoch_99.pth")
    net = build()
    state = {k.replace("module.", ""): v for k, v in torch.load(ck, map_location="cpu").items()}
    net.load_state_dict(state)
    net = net.to(dev).eval()

    ds = CarotidDataset(root=args.root,
                        list_file=os.path.join(LIST_DIR, "Zhongnan", "train.txt"),
                        split="train", img_size=224, augment=True)
    loader = DataLoader(ds, batch_size=args.bs, shuffle=False, num_workers=0)

    rows = []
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

        lin = out.detach().clone().requires_grad_(True)
        l_in = regional_hd_loss(lin, lab, term="sym", iters=args.iters, profile="tail", p=1.0)
        g_in = torch.autograd.grad(l_in, lin)[0]

        lf = out.detach().clone().requires_grad_(True)
        l_far = cvar_distance_tail_loss(lf, lab, q=args.q, d_offset=float(args.iters))
        g_far = torch.autograd.grad(l_far, lf)[0]

        cos_in = torch.nn.functional.cosine_similarity(g_in.flatten(), g_main.flatten(), dim=0)
        cos_far = torch.nn.functional.cosine_similarity(g_far.flatten(), g_main.flatten(), dim=0)
        rows.append(dict(main=float(l_main), lin=float(l_in), far=float(l_far),
                         rho_in=float(g_in.norm() / (g_main.norm() + 1e-12)),
                         rho_far=float(g_far.norm() / (g_main.norm() + 1e-12)),
                         cos_in=float(cos_in), cos_far=float(cos_far)))
        print("batch %d: L_main %.4f  L_in %.4f (rho %.3f)  L_far %.5f (rho %.3f)"
              % (bi, rows[-1]["main"], rows[-1]["lin"], rows[-1]["rho_in"],
                 rows[-1]["far"], rows[-1]["rho_far"]))

    m = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    print("\n## 平均（%d 批 × bs%d，%s）" % (len(rows), args.bs, ck))
    print("- L_main %.4f；L_in %.4f；L_far %.5f" % (m["main"], m["lin"], m["far"]))
    print("- rho_in %.4f，cos %.3f；rho_far %.4f，cos %.3f"
          % (m["rho_in"], m["cos_in"], m["rho_far"], m["cos_far"]))
    for s in (0.10, 0.18, 0.24, 0.30):
        print("  · 目标份额 %4.0f%% → w_in = %.2f，w_far = %.2f"
              % (s * 100, s / max(m["rho_in"], 1e-12), s / max(m["rho_far"], 1e-12)))
    print("  · 当前默认 w_in=0.41 / w_far=0.10 → 份额 %.1f%% / %.1f%%"
          % (0.41 * m["rho_in"] * 100, 0.10 * m["rho_far"] * 100))


if __name__ == "__main__":
    main()
