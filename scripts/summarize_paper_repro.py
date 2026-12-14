"""汇总 queue_repro_paper_3090.ps1 的 run：按方法 × 数据集给出 3-seed 均值±sd。

读每个快照目录的 metrics.csv（逐病例），先算该 run 的测试集均值，再对 seed 求均值±sd。
用法：python scripts/summarize_paper_repro.py [--model_root PATH]
"""
import argparse
import csv
import os
import re
from pathlib import Path

METHODS = [
    ("R50-base",     dict(sub="_s{seed}_{sub}_", must=["vitL0", "repro_base"], ban=[])),
    ("R50-deeplab",  dict(sub="_s{seed}_{sub}_", must=["deeplabv3p", "repro_deeplab"], ban=[])),
    ("R50-bdfr",     dict(sub="_s{seed}_{sub}_", must=["bdfr2_na", "repro_bdfr"], ban=[])),
    ("R50-fccf",     dict(sub="_s{seed}_{sub}_", must=["vitL0", "fgrcsp", "repro_fccf_r50"], ban=["sft_r50"])),
    ("R50-ours",     dict(sub="_s{seed}_{sub}_", must=["vitL0", "fgrcsp", "sft_r50"], ban=[])),
    ("UNet-base",    dict(sub="_s{seed}_{sub}_", must=["punet_c32", "repro_u32_unet"], ban=["unetpp", "fgrcsp"])),
    ("UNet-unetpp",  dict(sub="_s{seed}_{sub}_", must=["unetpp", "repro_u32_unetpp"], ban=[])),
    ("UNet-xnet",    dict(sub="_s{seed}_{sub}_", must=["xnet", "repro_u32_xnet"], ban=[])),
    ("UNet-goblet",  dict(sub="_s{seed}_{sub}_", must=["gobletnet", "repro_u32_goblet"], ban=[])),
    ("UNet-fdf",     dict(sub="_s{seed}_{sub}_", must=["fdfunet", "repro_u32_fdf"], ban=[])),
    ("UNet-fccf",    dict(sub="_s{seed}_{sub}_", must=["punet_c32", "fgrcsp", "repro_fccf_u32"], ban=[])),
    ("UNet-ours",    dict(sub="_s{seed}_{sub}_", must=["punet_c32", "fgrcsp", "sft_u32"], ban=[])),
]
SEEDS = [42, 317, 1029]
SUBSETS = ["SPARC", "Zhongnan"]


def run_stats(csv_path):
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    n = len(rows)
    dice = sum(float(r["dice"]) for r in rows) / n * 100.0
    assd = sum(float(r["assd"]) for r in rows) / n
    hd = sum(float(r["hd"]) for r in rows) / n
    darea = sum(abs(float(r["delta_area"])) for r in rows) / n
    return dict(dice=dice, assd=assd, hd=hd, adarea=darea, n=n)


def mean_sd(vals):
    if not vals:
        return None
    m = sum(vals) / len(vals)
    if len(vals) < 2:
        return m, 0.0
    var = sum((v - m) ** 2 for v in vals) / (len(vals) - 1)
    return m, var ** 0.5


def find_dir(model_root, seed, subset, spec):
    base = spec["sub"].format(seed=seed, sub=subset)
    hits = []
    for d in Path(model_root).iterdir():
        if not d.is_dir():
            continue
        name = d.name
        if base not in name:
            continue
        if any(m not in name for m in spec["must"]):
            continue
        if spec["ban"] and any(b in name for b in spec["ban"]):
            continue
        if (d / "metrics.csv").is_file():
            hits.append(d)
    return sorted(hits, key=lambda p: p.stat().st_mtime, reverse=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_root", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "model", "TU_Carotid224"))
    args = ap.parse_args()
    mr = os.path.abspath(args.model_root)
    print("model_root:", mr)
    if not os.path.isdir(mr):
        print("ERROR: model root not found")
        return 1
    for subset in SUBSETS:
        print(f"\n### {subset}")
        print("| 方法 | seeds | DSC (%) | ASSD | HD | |ΔArea| |")
        print("|---|---|---|---|---|---|")
        for name, spec in METHODS:
            per = {"dice": [], "assd": [], "hd": [], "adarea": []}
            used = []
            for seed in SEEDS:
                hits = find_dir(mr, seed, subset, spec)
                if not hits:
                    continue
                st = run_stats(hits[0] / "metrics.csv")
                if st is None:
                    continue
                used.append(seed)
                for k in per:
                    per[k].append(st[k])
            if not used:
                print(f"| {name} | — | — | — | — | — |")
                continue
            out = []
            for k in ("dice", "assd", "hd", "adarea"):
                ms = mean_sd(per[k])
                if k == "dice":
                    out.append(f"{ms[0]:.2f} ± {ms[1]:.2f}")
                else:
                    out.append(f"{ms[0]:.3f} ± {ms[1]:.3f}")
            print(f"| {name} | {','.join(map(str, used))} | " + " | ".join(out) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
