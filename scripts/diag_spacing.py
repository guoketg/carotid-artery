"""诊断官方列表里 NIfTI 的物理间距，以及 224 网格上的等效间距各向异性。

只读文件，不训练、不占 GPU。
"""
import os

import numpy as np
import nibabel as nib

ROOT = r"E:\mkl\code\datasets\Carotid2D"
SIZE = 224
LISTS = {
    "SPARC": [
        r"lists\lists_official\SPARC\train.txt",
        r"lists\lists_official\SPARC\val.txt",
        r"lists\lists_official\SPARC\test.txt",
    ],
    "Zhongnan": [
        r"lists\lists_official\Zhongnan\train.txt",
        r"lists\lists_official\Zhongnan\val.txt",
        r"lists\lists_official\Zhongnan\test.txt",
    ],
}


def pct(values, q):
    return float(np.percentile(values, q))


def main():
    for center, files in LISTS.items():
        rows = []
        missing = 0
        for list_file in files:
            with open(list_file, "r", encoding="utf-8") as f:
                for line in f:
                    rel = line.strip().replace("\\", "/")
                    if not rel:
                        continue
                    path = os.path.join(ROOT, rel)
                    if not os.path.exists(path):
                        missing += 1
                        continue
                    hdr = nib.load(path).header
                    h, w = hdr.get_data_shape()[:2]
                    zy, zx = hdr.get_zooms()[:2]
                    sy = float(zy) * float(h) / SIZE
                    sx = float(zx) * float(w) / SIZE
                    rows.append((float(zy), float(zx), sy, sx, sy / sx, h, w))
        if not rows:
            print(f"[{center}] no rows (missing={missing})")
            continue
        arr = np.asarray(rows, dtype=np.float64)
        zy, zx, sy, sx, ratio, h, w = [arr[:, i] for i in range(arr.shape[1])]
        print(f"\n[{center}] n={len(rows)} missing={missing}")
        print(f"  original zooms mm/px: zy median={np.median(zy):.4f} "
              f"({pct(zy,5):.4f}~{pct(zy,95):.4f}), "
              f"zx median={np.median(zx):.4f} ({pct(zx,5):.4f}~{pct(zx,95):.4f})")
        print(f"  original shape: H median={np.median(h):.0f} ({h.min():.0f}~{h.max():.0f}), "
              f"W median={np.median(w):.0f} ({w.min():.0f}~{w.max():.0f})")
        print(f"  224-grid effective spacing: sy median={np.median(sy):.4f} mm "
              f"({pct(sy,5):.4f}~{pct(sy,95):.4f}), "
              f"sx median={np.median(sx):.4f} mm ({pct(sx,5):.4f}~{pct(sx,95):.4f})")
        print(f"  sy/sx: median={np.median(ratio):.3f}, "
              f"p5={pct(ratio,5):.3f}, p25={pct(ratio,25):.3f}, "
              f"p75={pct(ratio,75):.3f}, p95={pct(ratio,95):.3f}")
        for thr in (1.1, 1.2, 1.5, 2.0):
            frac = float((ratio > thr).mean())
            print(f"  P(sy/sx > {thr:.1f}) = {frac:.3f}")


if __name__ == "__main__":
    main()
