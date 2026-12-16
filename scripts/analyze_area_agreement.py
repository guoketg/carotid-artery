"""按 Ours 的逐例结果重算斑块面积一致性（表 3、图 3/图 4）。

口径：delta_area（metrics.csv）为原分辨率网格上的 (预测面积-标注面积)*spacing 乘积（mm^2），
因此 pred_area = gt_area + delta_area；gt_area 由标签 NIfTI 中间层按头文件 spacing 重算。
"""
import argparse
import csv
import os

import nibabel as nib
import numpy as np
from scipy import stats


def load_rows(run_dir):
    with open(os.path.join(run_dir, "metrics.csv"), encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def gt_area_of(root, rel):
    img = nib.load(os.path.join(root, rel))
    oh, ow = img.header.get_data_shape()[:2]
    zooms = img.header.get_zooms()[:2]
    lab = nib.load(os.path.join(root, rel.replace(".nii.gz", "_label.nii.gz"))).get_fdata(dtype=np.float32)
    if lab.ndim == 3:
        lab = lab[..., lab.shape[-1] // 2]
    return float((lab > 0.5).sum()) * float(zooms[0]) * float(zooms[1]), (oh, ow)


def agreement(rows, root):
    gt, pred = [], []
    for r in rows:
        g, _ = gt_area_of(root, r["case"])
        gt.append(g)
        pred.append(g + float(r["delta_area"]))
    gt = np.asarray(gt)
    pred = np.asarray(pred)
    r_val = stats.pearsonr(gt, pred)
    fit = stats.linregress(gt, pred)
    diff = pred - gt
    bias = float(diff.mean())
    sd = float(diff.std(ddof=1))
    return dict(n=len(gt), r=float(r_val[0]), p=float(r_val[1]),
                slope=float(fit.slope), intercept=float(fit.intercept),
                bias=bias, loa_low=bias - 1.96 * sd, loa_high=bias + 1.96 * sd), gt, pred, diff


def plot_pair(gt, pred, diff, title, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=200)
    lim = [0, max(gt.max(), pred.max()) * 1.05]
    axes[0].scatter(gt, pred, s=12, alpha=0.7, edgecolors="none")
    axes[0].plot(lim, lim, ls="--", lw=1, color="gray", label="y = x")
    fit = np.polyfit(gt, pred, 1)
    xs = np.array(lim)
    axes[0].plot(xs, fit[0] * xs + fit[1], lw=1.2, color="#c0392b", label="fit")
    axes[0].set_xlim(lim)
    axes[0].set_ylim(lim)
    axes[0].set_xlabel("Manual area (mm$^2$)")
    axes[0].set_ylabel("Predicted area (mm$^2$)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_title("(a) Scatter", fontsize=10)

    axes[1].scatter((gt + pred) / 2, diff, s=12, alpha=0.7, edgecolors="none")
    bias = diff.mean()
    sd = diff.std(ddof=1)
    for y, style in ((bias, "-"), (bias + 1.96 * sd, "--"), (bias - 1.96 * sd, "--")):
        axes[1].axhline(y, ls=style, lw=1, color="#c0392b")
    axes[1].set_xlabel("Mean of manual and predicted (mm$^2$)")
    axes[1].set_ylabel("Predicted $-$ manual (mm$^2$)")
    axes[1].set_title("(b) Bland-Altman", fontsize=10)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def wilcoxon_p(a_dir, b_dir):
    a = {r["case"]: float(r["dice"]) for r in load_rows(a_dir)}
    b = {r["case"]: float(r["dice"]) for r in load_rows(b_dir)}
    cases = sorted(set(a) & set(b))
    stat, p = stats.wilcoxon([a[c] for c in cases], [b[c] for c in cases])
    return len(cases), float(stat), float(p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="Ours 的 run 目录（含 metrics.csv）")
    ap.add_argument("--root", default=r"H:\zc\SPARC\SPARC")
    ap.add_argument("--png", default=None)
    ap.add_argument("--title", default=None)
    args = ap.parse_args()
    s, gt, pred, diff = agreement(load_rows(args.run), args.root)
    print(f"n={s['n']} r={s['r']:.4f} p={s['p']:.2e} slope={s['slope']:.4f} "
          f"intercept={s['intercept']:.3f} bias={s['bias']:+.3f} LoA=[{s['loa_low']:+.2f}, {s['loa_high']:+.2f}]")
    if args.png:
        plot_pair(gt, pred, diff, args.title or os.path.basename(args.run)[:60], args.png)
