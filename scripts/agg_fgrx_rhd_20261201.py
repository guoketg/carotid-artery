# -*- coding: utf-8 -*-
"""FGR-Cross 三宿主矩阵 + R50 距离类损失全族汇总（2026-12-01）。

读数一律从各臂快照目录的 metrics.csv 逐例重算，不依赖控制台 test summary
（rhd64s / xf64s / rostfx 三批的 summary 行在收尾时丢失，权重与逐例结果完好）。
多种子的臂按 seed 求 mean±std（std 用总体标准差，与 results.md 既有口径一致）。

输出：
  logs/queue/fgrx_rhd_agg_20261201.md   两张 markdown 表 + 配对检验摘要
用法：
  venv\\Scripts\\python.exe scripts\\agg_fgrx_rhd_20261201.py
"""
import csv
import math
import os
import random
from collections import OrderedDict

ROOT = r"E:\mkl\code\python_code\model\TU_Carotid224"
OUT = r"E:\mkl\code\python_code\carotid-artery\logs\queue\fgrx_rhd_agg_20261201.md"
P = "TU_pretrain_R50-ViT-B_16_skip3_"
R50 = P + "vitL0_epo100_bs8_lr0.0001_224_s{seed}_{sub}"
UNET = P + "epo100_bs8_lr0.0001_224_s{seed}_{sub}"
TU = P + "epo100_bs8_lr0.0001_224_s{seed}_{sub}"
TAIL = "_lbcedicesum_a0rec_adamw_clip1"
SEEDS3 = (42, 317, 1029)


def load(dirname):
    p = os.path.join(ROOT, dirname, "metrics.csv")
    if not os.path.isfile(p):
        return None
    d = {}
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d[r["case"]] = {k: float(r[k]) for k in ("dice", "assd", "hd", "hd95")}
    return d or None


def mean_sd(xs):
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))
    return m, sd


def agg(dirnames):
    """多个 seed 目录 → 每指标的 mean±std；同时返回逐例平均（用于配对检验）。"""
    per = [load(d) for d in dirnames]
    per = [p for p in per if p]
    if not per:
        return None
    cases = sorted(set(per[0]) & set.intersection(*[set(p) for p in per]))
    out = {"n": len(cases), "seeds": len(per), "percase": {}}
    for k in ("dice", "assd", "hd", "hd95"):
        seed_means = [sum(p[c][k] for c in cases) / len(cases) for p in per]
        m, sd = mean_sd(seed_means)
        out[k] = (m, sd)
        out["percase"][k] = {
            c: sum(p[c][k] for p in per) / len(per) for c in cases
        }
    return out


def fmt(a, key, scale=1.0, dec=3, sd=True):
    m, s = a[key]
    m *= scale
    s *= scale
    if not sd or a["seeds"] == 1:
        return f"{m:.{dec}f}"
    return f"{m:.{dec}f}±{s:.{dec}f}"


def row(label, a, note=""):
    if a is None:
        return f"| {label} | — | — | — | — | — | {note} |"
    return (
        f"| {label} | {a['seeds']} | {fmt(a,'dice',100,3)} | "
        f"{fmt(a,'assd',1,5)} | {fmt(a,'hd',1,5)} | {fmt(a,'hd95',1,5)} | {note} |"
    )


def paired(arm, base, key, reps=4000, seed=7):
    """逐例配对 bootstrap：返回 (mean_diff, lo, hi, P(diff>0))。"""
    cases = sorted(set(arm["percase"][key]) & set(base["percase"][key]))
    d = [arm["percase"][key][c] - base["percase"][key][c] for c in cases]
    n = len(d)
    obs = sum(d) / n
    rnd = random.Random(seed)
    boots = []
    for _ in range(reps):
        boots.append(sum(d[rnd.randrange(n)] for _ in range(n)) / n)
    boots.sort()
    lo = boots[int(0.025 * reps)]
    hi = boots[int(0.975 * reps)]
    pgt = sum(1 for b in boots if b > 0) / reps
    return obs, lo, hi, pgt


def main():
    lines = []
    W = lines.append

    # ---------------- 表 A：FGR-Cross 三宿主 × 两库 ----------------
    W("## 表 A｜FGR-Cross 三宿主矩阵（a0 / lists_official / bs8 ga1 / 100ep / best-val）")
    W("")
    W("| 宿主 | 数据集 | 臂 | seeds | Dice | ASSD | HD | HD95 |")
    W("|---|---|---|---|---|---|---|---|")
    for host, tpl, tail in (("U-Net", UNET, "_lbcedicesum_punet_a0rec_adamw_clip1"),
                            ("R50+DC", R50, TAIL)):
        for sub in ("SPARC", "Zhongnan"):
            b = agg([tpl.format(seed=s, sub=sub) + tail for s in SEEDS3])
            W(f"| {host} | {sub} | " + row("baseline", b).lstrip("| "))
            if host == "U-Net":
                a = agg([tpl.format(seed=s, sub=sub) + "_fgr" + tail for s in SEEDS3])
                W(f"| {host} | {sub} | " + row("FGR（无 Cross）", a).lstrip("| "))
                c_old = agg([tpl.format(seed=42, sub=sub) + "_fgrc" + tail])
                W(f"| {host} | {sub} | " + row("FGR-Cross（11-28 首跑）", c_old).lstrip("| "))
                c = agg([tpl.format(seed=42, sub=sub) + "_fgrc_lbcedicesum_punet_r2u_a0rec_adamw_clip1"])
                W(f"| {host} | {sub} | " + row("FGR-Cross（12-01 重跑 r2u）", c).lstrip("| "))
                b2 = agg([tpl.format(seed=42, sub=sub) + "_lbcedicesum_punet_r2u_a0rec_adamw_clip1"])
                W(f"| {host} | {sub} | " + row("baseline（12-01 重跑 r2u）", b2).lstrip("| "))
            else:
                cs = [
                    R50.format(seed=s, sub=sub)
                    + ("_fgrc_lbcedicesum_xfix_a0rec_adamw_clip1" if s != 42
                       else "_fgrc_lbcedicesum_a0rec_adamw_clip1")
                    for s in SEEDS3
                ]
                c = agg(cs)
                W(f"| {host} | {sub} | " + row("FGR-Cross", c).lstrip("| "))
    for sub in ("SPARC", "Zhongnan"):
        b = agg([TU.format(seed=42, sub=sub) + TAIL])
        W(f"| TransUNet | {sub} | " + row("baseline", b).lstrip("| "))
        c = agg([TU.format(seed=42, sub=sub) + "_fgrc_lbcedicesum_tul12_a0rec_adamw_clip1"])
        W(f"| TransUNet | {sub} | " + row("FGR-Cross", c).lstrip("| "))
    W("")

    # ---------------- 表 B：R50 距离类损失全族 ----------------
    arms = OrderedDict([
        ("RHD sym I2 (w0.5)", "lrhd_TsymW0.5I2_bcedicesum"),
        ("RHD mean I16 (w0.19)", "lrhd_TsymW0.19I16_bcedicesum"),
        ("RHD tail p1 I16 (w0.41)", "lrhd_TsymW0.41I16_bcedicesum_Ptail1p0"),
        ("RHD tail p2 I8 (w0.18)", "lrhd_TsymW0.18I8_bcedicesum_Ptail2p0"),
        ("topk k16 (w0.005)", "lrhd_TsymW0.005_bcedicesum_PtopkK16T0p5S16p0"),
        ("topk k64 (w0.012)", "lrhd_TsymW0.012_bcedicesum_PtopkK64T0p5S16p0"),
        ("topk k256 (w0.032)", "lrhd_TsymW0.032_bcedicesum_PtopkK256T0p5S16p0"),
        ("topk k64 dose3x (w0.036)", "lrhd_TsymW0.036_bcedicesum_PtopkK64T0p5S16p0"),
        ("topk k64 dosehi (w0.06)", "lrhd_TsymW0.06_bcedicesum_PtopkK64T0p5S16p0"),
        ("topk k64 dosexhi (w0.12)", "lrhd_TsymW0.12_bcedicesum_PtopkK64T0p5S16p0"),
        ("topk k64 dosew25 (w0.25)", "lrhd_TsymW0.25_bcedicesum_PtopkK64T0p5S16p0"),
        ("topk k64 dosew5 (w0.5)", "lrhd_TsymW0.5_bcedicesum_PtopkK64T0p5S16p0"),
        ("topk k64 unit (w0.02)", "lrhd_TsymW0.02_bcedicesum_PtopkK64T0p5S16p0_Shunit"),
        ("topk k64 sqrt (w0.018)", "lrhd_TsymW0.018_bcedicesum_PtopkK64T0p5S16p0_Shsqrt"),
        ("topk k64 schedfast 0→0.06", "lrhd_TsymW0.06_bcedicesum_rschlinear_W0.0-0.06_s0p0_f0p3_PtopkK64T0p5S16p0"),
        ("CVaR tail", "lcvartail_W0.1Q0.1A0.05_bcedicesum"),
        ("RHD+CVaR 双窗", "lrhdcvar_hybI16P1p0Q0.02Win0.65Wfar0.07"),
        ("Boundary const (w5)", "lboundary_bcedicesum"),
        ("Boundary sched 0→5", "lboundary_bcedicesum_blschlinear_W0.0-5.0"),
    ])
    sched_new = {
        "SPARC": "lrhd_TsymW0.036_bcedice~5ac70902_s0p0_f0p3_PtopkK64T0p5S16p0_rhd64s",
        "Zhongnan": "lrhd_TsymW0.036_bced~fdafcf26_s0p0_f0p3_PtopkK64T0p5S16p0_rhd64s",
    }

    stats = {}
    W("## 表 B｜R50+DecoderCup 上的距离类损失全族（单 seed 42，基线为三种子）")
    W("")
    W("| 数据集 | 臂 | seeds | Dice | ASSD | HD | HD95 |")
    W("|---|---|---|---|---|---|---|")
    bases = {}
    for sub in ("Zhongnan", "SPARC"):
        b = agg([R50.format(seed=s, sub=sub) + TAIL for s in SEEDS3])
        bases[sub] = b
        W(f"| {sub} | " + row("baseline", b).lstrip("| "))
        items = list(arms.items()) + [("topk k64 爬升 0→0.036（新）", sched_new[sub])]
        for label, suffix in items:
            a = agg([R50.format(seed=42, sub=sub) + "_" + suffix + "_a0rec_adamw_clip1"])
            W(f"| {sub} | " + row(label, a).lstrip("| "))
            if a:
                dd = paired(a, b, "dice")
                dh = paired(a, b, "hd")
                stats[(sub, label)] = (dd, dh)
    W("")

    # ---------------- 配对检验摘要 ----------------
    W("## 配对检验摘要（逐例 bootstrap 4000 次，臂 vs 三种子基线逐例均值）")
    W("")
    W("判据沿用项目口径：Dice 提升 ≥ +0.5 且 HD 下降 ≥ 0.1 才算兑现。")
    W("")
    for sub in ("Zhongnan", "SPARC"):
        rows = [(k[1], v) for k, v in stats.items() if k[0] == sub]
        sig_d = [n for n, (dd, dh) in rows if dd[1] > 0]
        sig_h = [n for n, (dd, dh) in rows if dh[2] < 0]
        both = [n for n, (dd, dh) in rows if dd[1] > 0 and dh[2] < 0]
        pass_thr = [n for n, (dd, dh) in rows if dd[0] * 100 >= 0.5 and dh[0] <= -0.1]
        W(f"- {sub}：共 {len(rows)} 臂。Dice 显著为正 {len(sig_d)} 臂，HD 显著下降 {len(sig_h)} 臂，"
          f"两者同时显著 {len(both)} 臂，达到兑现判据 {len(pass_thr)} 臂。")
        if sig_d:
            W(f"  - Dice 显著为正：{'、'.join(sig_d)}")
        if sig_h:
            W(f"  - HD 显著下降：{'、'.join(sig_h)}")
        if pass_thr:
            W(f"  - 达判据：{'、'.join(pass_thr)}")
    W("")
    W("最好的三臂逐例配对细节（Dice 与 HD，95% CI）：")
    for sub, label in (("Zhongnan", "topk k64 (w0.012)"),
                       ("Zhongnan", "RHD tail p2 I8 (w0.18)"),
                       ("SPARC", "topk k64 schedfast 0→0.06")):
        if (sub, label) in stats:
            dd, dh = stats[(sub, label)]
            W(f"- {sub} / {label}：Dice 差 {dd[0]*100:+.3f} "
              f"[{dd[1]*100:+.3f},{dd[2]*100:+.3f}] P(>0)={dd[3]:.3f}；"
              f"HD 差 {dh[0]:+.5f} [{dh[1]:+.5f},{dh[2]:+.5f}] P(<0)={1-dh[3]:.3f}")

    text = "\n".join(lines) + "\n"
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()