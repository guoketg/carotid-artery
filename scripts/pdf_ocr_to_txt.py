"""扫描版 PDF -> TXT（RapidOCR）。

用法：
  python scripts/pdf_ocr_to_txt.py <input.pdf> <output.txt> [--scale 2]

输出按页分隔，行内按 OCR 框的位置重排，便于反复检索和阅读。
"""
import argparse
import os
import sys

import numpy as np
import pypdfium2 as pdfium
from rapidocr_onnxruntime import RapidOCR


def group_lines(boxes, texts):
    """把 OCR 框按 y 聚成行，行内按 x 排序。"""
    items = []
    for box, text in zip(boxes, texts):
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        items.append((sum(ys) / len(ys), min(xs), max(ys) - min(ys), text))
    items.sort(key=lambda t: (t[0], t[1]))

    lines, cur, cur_y = [], [], None
    for y, x, h, text in items:
        if cur_y is None or abs(y - cur_y) <= max(6.0, h * 0.6):
            cur.append((x, text))
            cur_y = y if cur_y is None else (cur_y + y) / 2
        else:
            cur.sort(key=lambda t: t[0])
            lines.append(" ".join(t for _, t in cur))
            cur, cur_y = [(x, text)], y
    if cur:
        cur.sort(key=lambda t: t[0])
        lines.append(" ".join(t for _, t in cur))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("out")
    ap.add_argument("--scale", type=float, default=2.0)
    args = ap.parse_args()

    engine = RapidOCR()
    pdf = pdfium.PdfDocument(args.pdf)
    chunks = []
    for i in range(len(pdf)):
        page = pdf[i]
        image = page.render(scale=args.scale).to_pil().convert("RGB")
        arr = np.array(image)
        result, _ = engine(arr)
        if not result:
            chunks.append("===== Page %d =====\n" % (i + 1))
            continue
        boxes = [r[0] for r in result]
        texts = [r[1] for r in result]
        lines = group_lines(boxes, texts)
        chunks.append("===== Page %d =====\n%s" % (i + 1, "\n".join(lines)))
        print("page %d/%d: %d lines" % (i + 1, len(pdf), len(lines)), flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n\n".join(chunks) + "\n")
    print("written:", args.out)


if __name__ == "__main__":
    sys.exit(main())
