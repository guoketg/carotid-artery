"""a0 损失轴读数汇总（2026-11-30）：从队列台账 + 日志 + 快照 metrics.csv 重算，供回填 results.md。

口径与 results.md §14 一致：Dice% / ASSD mm / HD mm 取各快照 metrics.csv 逐例平均，
Dice 三位小数、ASSD/HD 五位小数；另附 hd95 与 |ΔArea|。best-val epoch 取日志 select_val 行。
只读，不改任何文件。

用法：.\\venv\\Scripts\\python.exe scripts\\collect_a0_loss_results.py
输出：logs/queue/a0_loss_summary.csv（人读 + 可复核）
"""
import csv
import glob
import os
import re
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_ROOT = r"E:\mkl\code\python_code\model\TU_Carotid224"
QDIR = os.path.join(BASE, "logs", "queue")

LEDGERS = [
    "queue_a0_rhd_topk_status.csv",
    "supervisor_status.csv",
    "queue_a0_cvar_status.csv",
    "queue_a0_rhdcvar_status.csv",
    "queue_rost_r50_status.csv",
    "queue_rhd_v3_status.csv",
    "queue_r50_loss_tail_status.csv",
    "queue_a0_boundary_status.csv",
    "queue_a0_boundary_sched_status.csv",
    "queue_a0_fgr_rhd_gate_status.csv",
]

KEYS = ["loss", "rhd_profile", "rhd_term", "rhd_iters", "rhd_w", "rhd_topk",
        "rhd_topk_shape", "rhd_topk_scale", "rhd_sched", "rhd_w0", "rhd_w1",
        "rhd_ramp_frac", "rhd_gate", "rhd_p",
        "hyb_w_in", "hyb_w_far", "hyb_iters", "hyb_p", "hyb_q",
        "tl_w", "tl_q", "tl_area_w", "tl_base",
        "bl_w", "bl_base", "bl_sched", "bl_w0", "bl_w1", "bl_ramp_frac",
        "mom_w", "bdice_w", "bdice_tau", "dl_far_w", "dl_area_w", "dl_margin",
        "rost", "rost_mode", "freeze", "pretrained_from",
        "fgr", "fgr_v3", "fgr_cross", "ddbe", "ddbe_hf_op", "ddbe_nolf",
        "bdfr_v2", "dec_wrmm", "dec_wrmm_nolf",
        "arch", "unet_style", "unet_base", "subset", "recipe", "seed",
        "max_epochs", "batch_size"]


def read_text(path):
    """队列日志多为 PowerShell 重定向产物（UTF-16LE BOM），必须按 BOM 嗅探编码，
    否则用 utf-8 读会得到空串/乱码，静默漏掉整批 run（2026-11-30 踩到）。"""
    with open(path, "rb") as f:
        head = f.read(4)
    if head[:2] == b"\xff\xfe":
        enc = "utf-16-le"
    elif head[:2] == b"\xfe\xff":
        enc = "utf-16-be"
    elif head[:3] == b"\xef\xbb\xbf":
        enc = "utf-8-sig"
    else:
        enc = "utf-8"
    with open(path, encoding=enc, errors="ignore") as f:
        return f.read()


def snapshot_of(log):
    """从 'save model to <path>/TU_Carotid224/<name>/epoch_N.pth' 取 <name>。

    路径前缀两种都要认：2026-11-30 的 MAX_PATH 修复把 snapshot_path 改成 abspath，
    此后日志写绝对路径，早期日志写 '../model/...'，只认一种会静默漏臂。
    """
    pat = re.compile(r"save model to .*?TU_Carotid224[\\/](.+?)[\\/]epoch")
    last = None
    for line in read_text(log).splitlines():
        m = pat.search(line)
        if m:
            last = m.group(1)
    return last


def namespace_of(log):
    for line in read_text(log).splitlines():
        if "Namespace(" in line:
            return line
    return ""


def arg(ns, key):
    m = re.search(r"\b%s=([^,\)]+)" % re.escape(key), ns)
    return m.group(1).strip().strip("'\"") if m else ""


def best_epoch(log):
    ep = ""
    pat = re.compile(r"select_val:.*?epoch (\d+)")
    for line in read_text(log).splitlines():
        m = pat.search(line)
        if m:
            ep = m.group(1)
    return ep


def metrics_of(snap):
    p = os.path.join(MODEL_ROOT, snap, "metrics.csv")
    if not os.path.isfile(p):
        return None
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    if not rows:
        return None
    n = len(rows)

    def mean(k, scale=1.0, abs_=False):
        vals = [float(r[k]) for r in rows if r.get(k) not in (None, "")]
        if not vals:
            return float("nan")
        return sum(abs(v) if abs_ else v for v in vals) / len(vals) * scale

    return dict(n=n, dice=mean("dice", 100.0), assd=mean("assd"), hd=mean("hd"),
                hd95=mean("hd95"), darea=mean("delta_area", abs_=True))


def main():
    out = []
    seen = set()
    for led in LEDGERS:
        p = os.path.join(QDIR, led)
        if not os.path.isfile(p):
            continue
        for row in csv.DictReader(open(p, encoding="utf-8-sig")):
            job = row.get("job") or row.get("name") or ""
            log = row.get("log") or ""
            code = row.get("exit_code", "")
            if not job or not log or not os.path.isfile(log):
                continue
            # 收口判据用「日志有 test summary」而不是 exit_code：调度器接管孤儿后
            # 会把 exit_code 写成 'adopted'，只看 0 会静默漏掉已跑完的臂。
            txt = read_text(log)
            if "test summary" not in txt:
                continue
            ns = namespace_of(log)
            if arg(ns, "recipe") != "a0":
                continue
            snap = snapshot_of(log)
            if not snap:
                continue
            key = (job, snap)
            if key in seen:
                continue
            seen.add(key)
            m = metrics_of(snap)
            rec = dict(ledger=led, job=job, minutes=row.get("minutes", ""),
                       exit_code=code, best_epoch=best_epoch(log), snapshot=snap,
                       n="" if m is None else m["n"])
            for k in KEYS:
                rec[k] = arg(ns, k)
            for k in ("dice", "assd", "hd", "hd95", "darea"):
                rec[k] = "" if m is None else round(m[k], 5)
            out.append(rec)

    dst = os.path.join(QDIR, "a0_loss_summary.csv")
    cols = (["ledger", "job", "subset", "arch", "unet_style", "unet_base", "loss",
             "rhd_profile", "rhd_term", "rhd_iters", "rhd_w", "rhd_p", "rhd_topk",
             "rhd_topk_shape", "rhd_topk_scale", "rhd_sched", "rhd_w0", "rhd_w1",
             "rhd_ramp_frac", "rhd_gate",
             "hyb_w_in", "hyb_w_far", "hyb_iters", "hyb_p", "hyb_q",
             "tl_w", "tl_q", "tl_area_w", "tl_base",
             "bl_w", "bl_base", "bl_sched", "bl_w0", "bl_w1", "bl_ramp_frac",
             "mom_w", "bdice_w", "bdice_tau", "dl_far_w", "dl_area_w", "dl_margin",
             "rost", "rost_mode", "freeze", "pretrained_from",
             "fgr", "fgr_v3", "fgr_cross", "ddbe", "ddbe_hf_op", "ddbe_nolf",
             "bdfr_v2", "dec_wrmm", "dec_wrmm_nolf", "max_epochs", "batch_size",
             "seed", "best_epoch", "n", "dice", "assd", "hd", "hd95", "darea",
             "minutes", "exit_code", "snapshot"])
    with open(dst, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in out:
            w.writerow(r)
    print("共 %d 条 a0 run -> %s" % (len(out), dst))
    for r in out:
        print("%-28s %-9s %-10s prof=%-6s k=%-4s w=%-6s dice=%-8s assd=%-8s hd=%-8s ep=%s"
              % (r["job"], r["subset"], r["loss"], r["rhd_profile"], r["rhd_topk"],
                 r["rhd_w"], r["dice"], r["assd"], r["hd"], r["best_epoch"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())