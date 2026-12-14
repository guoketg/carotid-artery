# coding=utf-8
"""重跑臂读数有效性核查（只读，不训练）。

对每条臂检查四件事：
  1. 快照目录存在，metrics.csv 行数等于测试集大小（SPARC 160 / Zhongnan 191），且 case 不重复；
  2. 训练日志里有 "test summary"（证明 metrics.csv 是同一次训练末尾评估写的，不是旧文件）；
  3. 权重参数数与预期结构一致（base / +FGR / +FGR-Cross 三档）；
  4. FGR-Cross 与 FGR 两臂的读数不能完全相同（完全一致说明 Cross 没真正挂上）。

用法：python scripts/verify_rerun_arms.py
"""
import csv
import glob
import os
import statistics as st

import torch

ROOT = r"E:\mkl\code\python_code\model\TU_Carotid224"
LOG_DIR = r"E:\mkl\code\python_code\carotid-artery\logs\queue"
PRE_U = "TU_pretrain_R50-ViT-B_16_skip3_epo100_bs8_lr0.0001_224_s42_"
PRE_T = "TU_pretrain_R50-ViT-B_16_skip3_epo100_bs8_lr0.0001_224_s42_"
TEST_N = {"SPARC": 160, "Zhongnan": 191}

ARMS = []
for sub in ("SPARC", "Zhongnan"):
    ARMS += [
        ("unet-base", sub, PRE_U + sub + "_lbcedicesum_punet_r2u_a0rec_adamw_clip1", "unet-base"),
        ("unet-fgr", sub, PRE_U + sub + "_fgr_lbcedicesum_punet_r2u_a0rec_adamw_clip1", "unet-fgr"),
        ("unet-fgrc", sub, PRE_U + sub + "_fgrc_lbcedicesum_punet_r2u_a0rec_adamw_clip1", "unet-fgrc"),
        ("tu12-base", sub, PRE_T + sub + "_lbcedicesum_tul12_a0rec_adamw_clip1", "tu12-base"),
        ("tu12-fgr", sub, PRE_T + sub + "_fgr_lbcedicesum_tul12_a0rec_adamw_clip1", "tu12-fgr"),
        ("tu12-fgrc", sub, PRE_T + sub + "_fgrc_lbcedicesum_tul12_a0rec_adamw_clip1", "tu12-fgrc"),
    ]

EXPECT = {  # 参数量（由 CPU 冒烟得到，容差 1%）
    "unet-base": 28.96e6, "unet-fgr": 31.75e6, "unet-fgrc": 31.75e6,
    "tu12-base": 105.28e6, "tu12-fgr": 105.97e6, "tu12-fgrc": 106.13e6,
}

rows, per_arm = [], {}
for tag, sub, name, kind in ARMS:
    d = os.path.join(ROOT, name)
    m = os.path.join(d, "metrics.csv")
    if not os.path.isdir(d):
        rows.append((tag, sub, "缺目录", "", "", "", ""))
        continue
    if not os.path.exists(m):
        rows.append((tag, sub, "训练中/无 metrics", "", "", "", ""))
        continue
    with open(m, newline="", encoding="utf-8") as f:
        r = list(csv.DictReader(f))
    cases = [x["case"] for x in r]
    dice = st.mean(float(x["dice"]) for x in r) * 100
    hd = st.mean(float(x["hd"]) for x in r)
    assd = st.mean(float(x["assd"]) for x in r)
    log = os.path.join(d, "log.txt")
    has_sum = os.path.exists(log) and "test summary" in open(log, encoding="utf-8", errors="ignore").read()
    ck = os.path.join(d, "best_model.pth")
    npar = None
    if os.path.exists(ck):
        sd = torch.load(ck, map_location="cpu")
        sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
        npar = sum(v.numel() for v in sd.values())
    ok_n = len(r) == TEST_N[sub] and len(set(cases)) == len(r)
    ok_p = npar is not None and abs(npar - EXPECT[kind]) / EXPECT[kind] < 0.01
    rows.append((tag, sub, "OK" if (ok_n and has_sum and ok_p) else "CHECK",
                 len(r), "%.3f" % dice, "%.5f" % assd, "%.5f" % hd))
    per_arm[(tag, sub)] = (dice, assd, hd)

print("%-10s %-9s %-16s %4s %8s %9s %8s" % ("arm", "subset", "state", "n", "dice", "assd", "hd"))
for r in rows:
    print("%-10s %-9s %-16s %4s %8s %9s %8s" % r)

print("\nCross 是否真的与 FGR 不同（同 host + 同 subset）：")
for host in ("unet", "tu12"):
    for sub in ("SPARC", "Zhongnan"):
        a, b = per_arm.get((host + "-fgr", sub)), per_arm.get((host + "-fgrc", sub))
        if a and b:
            same = all(abs(x - y) < 1e-6 for x, y in zip(a, b))
            print("  %-5s %-9s %s" % (host, sub, "读数完全相同 → Cross 未生效" if same else "不同（表明确实改写了前向）"))
        else:
            print("  %-5s %-9s 尚未完成" % (host, sub))
