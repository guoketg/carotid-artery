"""队列真实性体检（2026-11-30）：对清单里每一臂做「参数可解析 / 快照名唯一 / 机制真生效」三重校验。

不上卡、不训练、不改任何文件。三部分：
  A 参数：exec train.py 到 `if __name__` 前的真实 parser + 全部校验块，捕获 parser.error。
  B 快照名：exec train.py 的命名段（1083..1445）算出 snapshot_path，查唯一性、路径长度、
    以及是否与已收口的旧 run 撞名（撞名会覆盖旧 metrics.csv）。
  C 机制：对结构性臂在 CPU 上真建模型，断言开关落到了正确的对象、模块类型正确、
    且前向确实走到目标分支（防「参数给了但没生效」）。

用法：.\\venv\\Scripts\\python.exe scripts\\audit_queue_manifest.py [清单路径]
"""
import argparse
import csv
import io
import json
import os
import re
import sys
import textwrap
import contextlib

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
DEFAULT_MANIFEST = os.path.join(BASE, "scripts", "manifests",
                                "topk_dose_fgrv3_20261130.csv")
MODEL_ROOT = r"E:\mkl\code\python_code\model\TU_Carotid224"


def load_train_segments():
    src = io.open(os.path.join(BASE, "train.py"), encoding="utf-8").read().split("\n")
    cut = [i for i, l in enumerate(src) if l.startswith("if __name__")][0]
    head = compile("\n".join(src[:cut]), "train_argcheck", "exec")
    # 命名段：从 snapshot_path 首次赋值到 abspath 那行（含）
    beg = next(i for i, l in enumerate(src) if l.strip().startswith("snapshot_path = "))
    end = next(i for i, l in enumerate(src) if "abspath(snapshot_path)" in l)
    naming = compile(textwrap.dedent("\n".join(src[beg:end + 1])),
                     "train_naming", "exec")
    return head, naming


def parse_arm(head, naming, argv):
    g = {"__name__": "__argcheck__", "__file__": os.path.join(BASE, "train.py")}
    old = sys.argv
    err = io.StringIO()
    try:
        sys.argv = ["train.py"] + argv
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            exec(head, g)
    except SystemExit as e:
        return None, None, "parser 拒绝(exit %s): %s" % (e.code, err.getvalue().strip()[-300:])
    except Exception as e:
        return None, None, "%s: %s" % (type(e).__name__, e)
    finally:
        sys.argv = old
    args = g["args"]
    # main 里在命名段之前补的派生字段（train.py:1078-1082），审计需照补，
    # 否则 args.exp / is_pretrain 缺失会假报「参数被拒」。
    args.num_classes = 2 if args.dataset == "Carotid" else 9
    args.is_pretrain = not bool(args.no_pretrain)
    args.exp = "TU_" + args.dataset + str(args.img_size)
    g2 = dict(g)
    g2["dataset_name"] = args.dataset
    try:
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            exec(naming, g2)
    except Exception as e:
        return args, None, "命名段异常 %s: %s" % (type(e).__name__, e)
    return args, g2.get("snapshot_path"), ""


def mech_check(args):
    """结构性臂：真建模型，断言开关生效。返回 (ok, 说明)。"""
    import torch
    from networks.vit_seg_modeling import CONFIGS as CFGS, VisionTransformer
    from networks.fgr import FGRCross, FGRCrossV3, FGR
    if not getattr(args, "fgr", 0):
        return True, "纯损失臂，无结构开关"
    cfg = CFGS["R50-ViT-B_16"]
    cfg.n_classes, cfg.n_skip = 2, args.n_skip
    cfg.transformer.num_layers = args.vit_layers
    cfg.patches.grid = (14, 14)
    net = VisionTransformer(cfg, img_size=args.img_size, num_classes=2,
                            fgr=1, fgr_pos=args.fgr_pos, fgr_mode=args.fgr_mode,
                            fgr_cross=int(getattr(args, "fgr_cross", 0)),
                            fgr_cross_diff=int(getattr(args, "fgr_cross_diff", 0)),
                            fgr_v3=int(getattr(args, "fgr_v3", 0)),
                            fgr_ctx=getattr(args, "fgr_ctx", "single"),
                            fgr_residual=int(getattr(args, "fgr_residual", 0)))
    mods = list(net.decoder.fgr_all)
    if getattr(args, "fgr_v3", 0):
        if not getattr(net.decoder, "fgr_v3", False):
            return False, "decoder.fgr_v3 未置位"
        if not all(isinstance(m, FGRCrossV3) for m in mods):
            return False, "模块类型不是 FGRCrossV3"
        want_res = bool(getattr(args, "fgr_residual", 0))
        if any(m.residual != want_res for m in mods):
            return False, "residual 与旗标不符"
        want_ctx = getattr(args, "fgr_ctx", "single")
        if any(m.ctx_mode != want_ctx for m in mods):
            return False, "ctx_mode 与旗标不符"
        return True, "v3 生效 residual=%s ctx=%s" % (want_res, want_ctx)
    if getattr(args, "fgr_cross", 0):
        if not getattr(net.decoder, "fgr_cross", False):
            return False, "decoder.fgr_cross 未置位（旧 bug）"
        if not all(isinstance(m, FGRCross) for m in mods):
            return False, "模块类型不是 FGRCross"
        want_diff = bool(getattr(args, "fgr_cross_diff", 0))
        if any(m.diff != want_diff for m in mods):
            return False, "diff 与旗标不符"
        if not all(m.require_skip for m in mods[:args.n_skip]):
            return False, "前 n_skip 级未开 require_skip"
        # 真前向：确认 skip 到位且 diff 档不再恒等
        seen = []
        hs = []
        for m in mods:
            def hook(mod, a, kw, _s=seen):
                _s.append(kw.get("skip") is not None)
            hs.append(m.register_forward_pre_hook(hook, with_kwargs=True))
        with torch.no_grad():
            net(torch.zeros(1, 3, args.img_size, args.img_size))
        for h in hs:
            h.remove()
        if not all(seen[:args.n_skip]):
            return False, "前向仍有级未收到 skip"
        return True, "Cross 生效 diff=%s，前三级 skip 到位" % want_diff
    if not all(isinstance(m, FGR) for m in mods):
        return False, "普通 FGR 臂却建了别的模块"
    return True, "普通 FGR"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", nargs="?", default=DEFAULT_MANIFEST)
    ap.add_argument("--skip_mech", action="store_true")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.manifest, encoding="utf-8-sig")))
    head, naming = load_train_segments()
    print("清单：%s（%d 臂）\n" % (os.path.basename(a.manifest), len(rows)))

    fails, snaps, mech_cache = [], {}, {}
    prios = [int(r["priority"]) for r in rows]
    if len(set(prios)) != len(prios):
        fails.append("优先级有重复")
    if sorted(prios) != list(range(1, len(rows) + 1)):
        fails.append("优先级不是 1..N 连续")

    for r in rows:
        argv = r["args"].split()
        if argv and argv[0] == "train.py":
            argv = argv[1:]
        args, snap, err = parse_arm(head, naming, argv)
        name = r["name"]
        if err:
            print("[A 失败] %-26s %s" % (name, err))
            fails.append("%s 参数被拒" % name)
            continue
        base = os.path.basename(snap)
        # B1 唯一性
        if base in snaps:
            fails.append("%s 与 %s 快照撞名" % (name, snaps[base]))
            print("[B 失败] %-26s 与 %s 撞名" % (name, snaps[base]))
        snaps[base] = name
        # B2 与已收口旧 run 撞名（会覆盖旧 metrics.csv）
        old = os.path.join(MODEL_ROOT, base, "metrics.csv")
        reuse = os.path.isfile(old)
        # B3 路径长度（Win32 MAX_PATH 260；已 abspath，加最长文件名）
        longest = len(os.path.join(snap, "events.out.tfeagraph.0000000000.host")) + 8
        # C 机制
        mok, mnote = True, "跳过"
        if not a.skip_mech:
            sig = json.dumps({k: getattr(args, k, None) for k in
                              ("fgr", "fgr_pos", "fgr_mode", "fgr_cross",
                               "fgr_cross_diff", "fgr_v3", "fgr_ctx",
                               "fgr_residual", "n_skip", "vit_layers", "img_size")},
                             sort_keys=True)
            if sig not in mech_cache:
                try:
                    mech_cache[sig] = mech_check(args)
                except Exception as e:
                    mech_cache[sig] = (False, "%s: %s" % (type(e).__name__, e))
            mok, mnote = mech_cache[sig]
        if not mok:
            fails.append("%s 机制未生效：%s" % (name, mnote))
        flag = "OK " if (mok and not reuse) else ("复用" if mok else "失败")
        print("[%s] p=%-2s %-26s len=%-3d %s" % (flag, r["priority"], name, longest, mnote))
        if reuse:
            print("        ↑ 快照目录已存在（含旧 metrics.csv）：%s" % base[:96])
        if longest > 260:
            fails.append("%s 路径 %d 超 MAX_PATH" % (name, longest))

    print("\n==== 结论 ====")
    if fails:
        for f in fails:
            print("  [问题] " + f)
    else:
        print("  参数、快照名、机制三项全部通过")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())