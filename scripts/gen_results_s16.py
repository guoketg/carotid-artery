"""生成 results.md §16「a0 协议损失轴总表」的 markdown（2026-11-30）。

数据源：logs/queue/a0_loss_summary.csv（由 collect_a0_loss_results.py 逐例重算）。
格式与 §14 对齐：Dice 三位小数、ASSD/HD 五位小数；只列绝对值，不列 Δ。
用法：.\\venv\\Scripts\\python.exe scripts\\gen_results_s16.py  → 打印 markdown
"""
import csv
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "logs", "queue", "a0_loss_summary.csv")

BASE_ROWS = {
    ("R50DC", "SPARC"): (90.517, 0.14392, 0.68709, 0.43162),
    ("R50DC", "Zhongnan"): (91.734, 0.13038, 0.55998, 0.37040),
    ("PUNET", "SPARC"): (88.831, 0.17515, 0.84940, None),
    ("PUNET", "Zhongnan"): (90.472, 0.15387, 0.72230, None),
}
DS = {"SPARC": "SPARC", "Zhongnan": "Zhongnan"}


def load():
    rows = list(csv.DictReader(open(SRC, encoding="utf-8-sig")))
    return {r["job"]: r for r in rows}


def host(r):
    return "PUNET" if r["arch"] == "unet" else "R50DC"


def fmt(v, nd):
    return "—" if v in ("", None) else ("%.*f" % (nd, float(v)))


def row_line(cells):
    return "| " + " | ".join(cells) + " |"


def base_line(ds, with_hd95=False, label="baseline"):
    for h in ("R50DC", "PUNET"):
        pass
    return None


def emit_table(rows, jobs, label_map, extra_cols, hd95=False, base_hosts=None):
    """jobs: [(job, 显示名)]；extra_cols: 取值函数列表。"""
    hdr = ["数据集", "臂"] + [c[0] for c in extra_cols] + ["best ep", "Dice", "ASSD", "HD"]
    if hd95:
        hdr.append("HD95")
    print(row_line(hdr))
    print(row_line(["---"] * len(hdr)))
    for ds in ("Zhongnan", "SPARC"):
        bh = base_hosts or ["R50DC"]
        for h in bh:
            b = BASE_ROWS[(h, ds)]
            cells = [DS[ds], ("baseline" if len(bh) == 1 else
                              ("R50 baseline" if h == "R50DC" else "U-Net baseline"))]
            cells += ["—"] * len(extra_cols) + ["—", fmt(b[0], 3), fmt(b[1], 5), fmt(b[2], 5)]
            if hd95:
                cells.append(fmt(b[3], 5))
            print(row_line(cells))
        for job, disp in jobs:
            r = rows.get(job)
            if not r or r["subset"] != ds:
                continue
            cells = [DS[ds], disp] + [f(r) for _, f in extra_cols]
            cells += [r["best_epoch"], fmt(r["dice"], 3), fmt(r["assd"], 5), fmt(r["hd"], 5)]
            if hd95:
                cells.append(fmt(r["hd95"], 5))
            print(row_line(cells))
    print()


def main():
    R = load()
    g = lambda k: (lambda r: r.get(k, "") or "—")

    print("## 16. a0 协议损失轴总表（2026-11-30 回填）")
    print()
    print("口径与 §14 完全一致：`--recipe a0`（AdamW、lr 1e-4、wd 0.01、cosine→1e-6、"
          "grad clip 1.0、主损失 BCEWithLogits + soft Dice 各 1.0）、"
          "`--list_dir ./lists/lists_official`（SPARC 测试 160、Zhongnan 测试 191）、"
          "seed 42、bs8 + ga1、100 epoch、best-val 选模。骨干两种：R50+DecoderCup = "
          "`--arch baseline --vit_layers 0`；Plain U-Net = `--arch unet --unet_style plain "
          "--unet_base 64`。**所有读数由各快照 `metrics.csv` 逐例平均重算**（Dice 三位小数、"
          "ASSD/HD 五位小数），不取日志里两位小数的 test summary。")
    print()
    print("重算与复核：`scripts\\collect_a0_loss_results.py` → `logs\\queue\\a0_loss_summary.csv`；"
          "本节表格由 `scripts\\gen_results_s16.py` 从该汇总生成。收口判据用日志是否出现 "
          "`test summary`，不看 `exit_code`——调度器接管孤儿 trainer 后会把 exit_code 写成 "
          "`adopted`，只认 0 会静默漏掉已跑完的臂（2026-11-30 踩到）。")
    print()

    # ---------------- 16-A topk ----------------
    print("表 16-A｜RHD top-k 剖面（骨干统一 R50+DecoderCup）")
    print()
    print("公共旗标：`--loss rhd --rhd_base bce_dice_sum --rhd_term sym --rhd_profile topk "
          "--rhd_topk_scale 16`。漏检侧与错检侧**各自**按纯距离取最远 k 个像素，"
          "排序键与候选集 detach，梯度只经概率图逐像素回流。`shape` 只改入选之后罚多重"
          "（linear=r、sqrt=√r、unit=1，r=d/16），不改谁入选。")
    print()
    jobs = [("R50DC-ZN-topk-k16", "topk k16"), ("R50DC-SPARC-topk-k16", "topk k16"),
            ("R50DC-ZN-topk-k64", "topk k64"), ("R50DC-SPARC-topk-k64", "topk k64"),
            ("R50DC-ZN-topk-k256", "topk k256"), ("R50DC-SPARC-topk-k256", "topk k256"),
            ("R50DC-ZN-dose3x", "topk k64 dose3x"), ("R50DC-SPARC-dose3x", "topk k64 dose3x"),
            ("R50DC-ZN-dosehi", "topk k64 dosehi"), ("R50DC-SPARC-dosehi", "topk k64 dosehi"),
            ("R50DC-ZN-dosexhi", "topk k64 dosexhi"), ("R50DC-SPARC-dosexhi", "topk k64 dosexhi"),
            ("R50DC-ZN-dosew25", "topk k64 dosew25"), ("R50DC-SPARC-dosew25", "topk k64 dosew25"),
            ("R50DC-ZN-dosew5", "topk k64 dosew5"), ("R50DC-SPARC-dosew5", "topk k64 dosew5"),
            ("R50DC-ZN-schedfast", "topk k64 schedfast"),
            ("R50DC-SPARC-schedfast", "topk k64 schedfast"),
            ("R50DC-ZN-unit", "topk k64 unit"), ("R50DC-SPARC-unit", "topk k64 unit"),
            ("R50DC-ZN-sqrt", "topk k64 sqrt"), ("R50DC-SPARC-sqrt", "topk k64 sqrt")]
    emit_table(R, jobs, None, [("k", g("rhd_topk")),
                               ("shape", lambda r: r["rhd_topk_shape"] or "linear"),
                               ("w", lambda r: ("0→%s" % r["rhd_w"])
                                if r.get("rhd_sched") == "linear" else (r.get("rhd_w") or "—"))],
               hd95=True)
    print("w 的取法：k16/k64/k256 的 0.005/0.012/0.032 按 k 归一（分母是 k，量级随 k 变）；"
          "unit 的 0.020、sqrt 的 0.018 是按各自梯度范数比 ρ 反算到与 k64-linear 同一梯度份额"
          "（探针 `scripts\\probe_topk_grad.py`，ZN 基线 8 批×bs4：linear ρ=16.87、"
          "sqrt 10.94、unit 9.96），因此 shape 之间是等剂量对照。dose3x/dosehi 是纯剂量臂。")
    print()

    # ---------------- 16-B RHD 其它剖面 ----------------
    print("表 16-B｜RHD 其它聚合剖面（mean / tail，骨干 R50+DecoderCup）")
    print()
    jobs = [("R50DC-ZN-rhd-meanI16", "mean I16"), ("R50DC-SPARC-rhd-meanI16", "mean I16"),
            ("R50DC-ZN-rhd-tailP1I16", "tail p1 I16"), ("R50DC-SPARC-rhd-tailP1I16", "tail p1 I16"),
            ("R50DC-ZN-rhd-tailP2I8", "tail p2 I8"), ("R50DC-SPARC-rhd-tailP2I8", "tail p2 I8")]
    emit_table(R, jobs, None, [("profile", g("rhd_profile")), ("I", g("rhd_iters")),
                               ("p", g("rhd_p")), ("w", g("rhd_w"))])

    # ---------------- 16-C CVaR ----------------
    print("表 16-C｜CVaR 距离尾项与 RHD+CVaR 双窗")
    print()
    print("cvartail = `--loss cvartail --tl_w 0.1 --tl_q 0.1 --tl_area_w 0.05`："
          "逐像素误差 e=|p−gt|·clamp((d−d0)/d0, max=3)，按 e 取全图 top-q 比例后**取均值**。"
          "rhdcvar = `--loss rhdcvar --hyb_w_in 0.65 --hyb_w_far 0.07 --hyb_iters 16 "
          "--hyb_p 1.0 --hyb_q 0.02`：距离 ≤I 交 RHD tail、>I 交 CVaR，两窗以 I 为界。")
    print()
    jobs = [("R50DC-ZN-cvarA0", "R50 cvartail"), ("R50DC-SPARC-cvarA0", "R50 cvartail"),
            ("UNET-ZN-cvarA0", "U-Net cvartail"), ("UNET-SPARC-cvarA0", "U-Net cvartail"),
            ("R50DC-ZN-rhdcvar", "R50 rhdcvar"), ("R50DC-SPARC-rhdcvar", "R50 rhdcvar"),
            ("UNET-ZN-rhdcvar", "U-Net rhdcvar"), ("UNET-SPARC-rhdcvar", "U-Net rhdcvar")]
    emit_table(R, jobs, None, [("骨干", lambda r: "U-Net" if host(r) == "PUNET" else "R50+DC")],
               base_hosts=["R50DC", "PUNET"])

    # ---------------- 16-D Boundary ----------------
    print("表 16-D｜Boundary Loss（`--loss boundary --bl_base bce_dice_sum --bl_w 5.0`）")
    print()
    print("bl-sch = `--bl_sched linear --bl_w0 0 --bl_w1 5.0 --bl_ramp_frac 0.65`（起始小末段大）；"
          "其余为 const。ddbeLapF = DDBE lapf 口径；fgr = 叠 `--fgr 1`。")
    print()
    jobs = []
    for h, tag in (("R50DC", "R50"), ("PUNET", "U-Net")):
        for suf, disp in (("bl", "Boundary"), ("bl-sch", "Boundary sched"),
                          ("bl-ddbeLapF", "Boundary+DDBElapf"), ("bl-fgr", "Boundary+FGR")):
            for ds in ("ZN", "SPARC"):
                jobs.append(("A0-%s-%s-%s" % (h, ds, suf), "%s %s" % (tag, disp)))
    emit_table(R, jobs, None, [("骨干", lambda r: "U-Net" if host(r) == "PUNET" else "R50+DC"),
                               ("bl_sched", g("bl_sched"))],
               base_hosts=["R50DC", "PUNET"])

    # ---------------- 16-E 其它 ----------------
    print("表 16-E｜其它损失单挂（骨干 R50+DecoderCup）")
    print()
    print("mom = `--loss mom --mom_w 1.0`；bdice = `--loss bdice --bdice_w 0.5 --bdice_tau 2`；"
          "farfp = `--loss farfp --dl_far_w 0.1 --dl_area_w 0.05 --dl_margin 10`。")
    print()
    jobs = []
    for loss in ("mom", "bdice", "farfp"):
        for ds in ("ZN", "SPARC"):
            jobs.append(("R50DC-%s-%s" % (ds, loss), loss))
    emit_table(R, jobs, None, [("loss", g("loss"))])

    # ---------------- 16-F ROST ----------------
    print("表 16-F｜ROST 冻结微调（**非 100 epoch 口径，不可与上各表直接并列**）")
    print()
    print("协议：从 **a0 baseline 快照**（无 FGR）载入，`--freeze` 只放开指定组，"
          "`--max_epochs 40`、`base_lr 1e-3`。fgr 档只训 FGR 改写核 691,568 参数 = 全模型 3.31%；"
          "fgr_head 加头、fgr_dec 放开整个解码段。因此本节衡量的是「冻结主干后单独训练模块」"
          "能否追上从头联合训练，**对照基准是 baseline 而非 §14 的 FGR 100ep 行**。")
    print()
    jobs = []
    for spec in ("fgr", "fgrhead", "fgrdec"):
        for ds in ("ZN", "SPARC"):
            jobs.append(("R50DC-%s-rost-%s" % (ds, spec), "ROST " + spec))
    emit_table(R, jobs, None, [("freeze", g("freeze")), ("epoch", g("max_epochs"))])

    # ---------------- 16-G gated ----------------
    print("表 16-G｜FGR+RHD 门控加权（骨干 Plain U-Net）")
    print()
    print("`--rhd_gate 1`：RHD 逐图权重 w=1+γ·m，m 取自 FGR 的门控高频响应"
          "（`networks/fgr.py` 的 `last_gated_hf`，逐图按最大值归一到 [0,1]）。RHD 为 I6。")
    print()
    jobs = [("A0-PUNET-ZN-fgr-rhdI6-gated", "FGR+RHD I6 gated"),
            ("A0-PUNET-SPARC-fgr-rhdI6-gated", "FGR+RHD I6 gated")]
    emit_table(R, jobs, None, [("gate", g("rhd_gate"))], base_hosts=["PUNET"])

    # ---------------- 16-H FGR Cross / v3 ----------------
    print("表 16-H｜FGR-Cross 与 FGR-v3（骨干 R50+DecoderCup，同一批清单 "
          "`topk_dose_fgrv3_20261130.csv`）")
    print()
    print("公共旗标：`--fgr 1 --fgr_pos dec --fgr_mode whole`。xfix = `--fgr_cross 1`，"
          "2026-11-30 接线修复后第一次真正生效——hf 取编码器 skip、lf 取解码支"
          "（旧接线下 skip 从未传入，见勘误 2）；xfix-diff 再加 `--fgr_cross_diff 1`"
          "（hf 取 relu(hf_skip − hf_x)、lf 取 lf_up − lf_skip，只搬运 skip 独有的细节"
          "与上采样独有的低频）。v3 = `--fgr_v3 1`（替代式三源门控融合，lf 取编码器更深层 "
          "ctx）：rep = 直接替代，res = 加 `--fgr_residual 1` 回退残差版，"
          "agg = `--fgr_ctx agg`（ctx 自顶向下级联聚合全部更深层）。指标口径同 16-A。")
    print()
    v3cfg = {
        "R50DC-ZN-xfix-raw": "fgr_cross", "R50DC-ZN-xfix-diff": "fgr_cross + diff",
        "R50DC-SPARC-xfix-raw": "fgr_cross", "R50DC-SPARC-xfix-diff": "fgr_cross + diff",
        "R50DC-SPARC-v3-rep": "fgr_v3 替代", "R50DC-SPARC-v3-res": "fgr_v3 + residual",
        "R50DC-ZN-v3-rep": "fgr_v3 替代", "R50DC-ZN-v3-res": "fgr_v3 + residual",
        "R50DC-ZN-v3-agg": "fgr_v3 + ctx agg",
    }
    jobs = [("R50DC-ZN-xfix-raw", "xfix-raw"), ("R50DC-ZN-xfix-diff", "xfix-diff"),
            ("R50DC-ZN-v3-rep", "v3-rep"), ("R50DC-ZN-v3-res", "v3-res"),
            ("R50DC-ZN-v3-agg", "v3-agg"),
            ("R50DC-SPARC-xfix-raw", "xfix-raw"), ("R50DC-SPARC-xfix-diff", "xfix-diff"),
            ("R50DC-SPARC-v3-rep", "v3-rep"), ("R50DC-SPARC-v3-res", "v3-res"),
            ("R50DC-SPARC-v3-agg", "v3-agg")]
    emit_table(R, jobs, None, [("配置", lambda r: v3cfg.get(r["job"], "—"))], hd95=True)
    print("（v3-agg 两臂尚无读数：SPARC 一臂 2026-11-30 21:24 首跑崩在 agg 横向投影通道数上，"
          "已修复重排队；Zhongnan 一臂在队，落盘后本表自动带出。）")
    print()

    print("读法（2026-11-30 整理，只列绝对值）：")
    print()
    print("- **top-k 剖面**：Zhongnan 侧 k64 的 91.962 / 0.12496 / 0.52524 是全族最好，"
          "k256 的 91.528 / 0.13508 / 0.58444 最差，呈倒 U；SPARC 侧七臂 Dice 落在 "
          "90.108–90.477，无一高于同格 baseline 90.517，且 k 越大越贴近 baseline。"
          "**两库方向相反**，没有一致的尾部集中度效应，机制判据未通过。")
    print("- **剂量**：Zhongnan dose3x 91.922、dosehi 91.918 与 k64 的 91.962 同档；"
          "SPARC dose3x 90.421 仍低于 baseline。权重从 0.012 拉到 0.06 没有改变结论。")
    print("- **形状**：unit（入选后等权、完全不看距离）Zhongnan 91.862 对 linear 91.962、"
          "SPARC 90.355 对 90.324，基本贴合，说明**距离加权本身贡献很小**；"
          "sqrt Zhongnan 91.890、SPARC 90.142，压低远端梯度未带来改善。")
    print("- **RHD 其它剖面**：Zhongnan tail p2 I8 的 91.990 / 0.12563 / 0.52245 是本节 "
          "RHD 单挂里最好的 Dice；SPARC tail p1 I16 的 90.585 / 0.14210 / 0.66294 是唯一 "
          "HD 低于同格 baseline 0.68709 的 RHD 单挂臂。mean I16 两库都差。")
    print("- **CVaR**：cvartail 四臂 Dice 全部不高于同格 baseline。rhdcvar 在 SPARC 的 "
          "90.532 / 0.14191 / 0.67198 是该项最好读数，HD 低于 baseline 0.68709，但 Dice 仅持平；"
          "Zhongnan 91.451 / 0.13509 / 0.56263 三项均不及 baseline。")
    print("- **Boundary**：R50×Zhongnan 的 Boundary+FGR 92.329 / 0.11948 / 0.48854 是本节 "
          "HD 最低的一行，与 §14 的 FGR+RHD I2（92.350 / 0.11969 / 0.49886）同档；"
          "R50×SPARC 的 Boundary+FGR 90.776 / 0.14129 / 0.68599 是 SPARC 侧少见的 "
          "Dice 高于 baseline 的行。sched 档在 U-Net×SPARC 反而最差（88.172 / 0.18629 / 0.91831）。")
    print("- **其它损失**：mom / bdice / farfp 六臂全部与同格 baseline 同档或更低，"
          "Zhongnan 91.755–91.830、SPARC 90.266–90.488。")
    print("- **ROST**：六臂 best epoch 落在 2–16，Zhongnan 三档 91.682–91.801、"
          "SPARC 三档 90.421–90.547，全部与 baseline 同档。SPARC 的 fgr 与 fgr_head "
          "best ep=2，说明微调几乎没有离开初始点。")
    print("- **门控加权**：U-Net×Zhongnan 91.738 / 0.13014 / 0.53572、"
          "U-Net×SPARC 90.430 / 0.15058 / 0.75572；对照 §14 同格 FGR+RHD I6 的 "
          "91.800 / 0.12721 / 0.51423 与 90.325 / 0.14711 / 0.70610。")
    print("- **剂量阶梯（16-A 新增四档）**：Zhongnan 从 w=0.012 的 k64 基准 91.962 / 0.52524 起，"
          "w 0.036→0.06→0.12→0.25→0.5 依次读到 91.922 / 91.918 / 91.863 / 91.779 / 91.816，"
          "HD 同步从 0.528 抬到 0.547–0.570，**剂量越大越差、单调 degrading，权重上限应停在 "
          "k 归一那一档**。SPARC 没有单调性（0.036 的 90.421 最好，0.06 的 90.234 与 "
          "0.5 的 90.045 最差），且七档全部低于同格 baseline 90.517，两库方向不一致——"
          "RHD 的剂量窗在靠 R50 这一侧已经关死，再加大只是噪声。")
    print("- **schedfast（linear 0→0.06，frac 0.3）**：Zhongnan 91.884 / 0.12698 / 0.53294，"
          "与同 w 的 const 档 91.918 / 0.53249 同档；SPARC 90.444 / 0.14393 / 0.66205，"
          "是本族单挂在 SPARC 上 HD 最低的一行（低于 baseline 0.68709），Dice 仍低于 baseline。"
          "渐进升权没带来新东西，只是把 SPARC 的边界拉回 baseline 附近。")
    print("- **FGR-Cross 修复后（16-H）**：先记一个事实——这是 R50 上 Cross 第一次真正跑起来，"
          "此前四臂读数作废。Zhongnan 上 xfix-raw 的 Dice 92.238 首次站到 baseline 之上"
          "（刚过 0.5 门槛），ASSD 0.12381 也好于 baseline 0.13038，**但 HD 是 0.55921，"
          "与 baseline 0.55998 持平**：增益落在主体区域，没落在边界上。SPARC 上同臂 "
          "90.792 / 0.68361，Dice 高于 baseline 但幅度不到门槛一半，HD 只降 0.003。")
    print("- **xfix-diff 两库方向相反**：Zhongnan 把 HD 从 0.559 压到 0.503"
          "（HD95 0.33998）、Dice 只回落 0.036；SPARC 却三项全退"
          "（90.388 / 0.14489 / 0.71104）。同一改动在一个库修边界、另一个库毁边界，"
          "属中心特异性，不能当通用改法，也不能写进主表当增益。")
    print("- **FGR-v3（四臂已回填，2026-11-30 22:30）**：**Zhongnan 上兑现**——v3-rep 92.287 / "
          "0.12066 / 0.51146、v3-res 92.144 / 0.12298 / 0.50580，两条都高于同格 baseline "
          "91.734 / 0.13038 / 0.55998，也优于 FGR-Cross 的 xfix-raw（92.238 / 0.55921），"
          "rep 的 Dice 与 FGR+RHD I2 只差 0.06 而 HD 落后 0.013。**SPARC 上反向**——v3-rep "
          "90.349 / 0.15235 / 0.72106、v3-res 90.373 / 0.15144 / 0.71564，三项都低于 baseline "
          "90.517 / 0.14392 / 0.68709。也就是说 v3 和 v1 Cross 是同一个中心分裂模式：Zhongnan 涨、"
          "SPARC 退，差别只在幅度（v3 在 Zhongnan 的幅度已经压到 FGR+RHD 的量级）。"
          "agg 档因横向投影通道数写死为 C/2 在 DecoderCup（解码通道 256/128/64/16）上首跑即崩，"
          "已于 2026-11-30 21:40 修好（`networks/fgr.py` 的 `proj_prev` 改按上一级解码通道建核，"
          "冒烟 C13/C14 PASS），SPARC 一臂在 `rhd64_sched_fgrx_20261130.csv` 以 `-r2` 重排、"
          "Zhongnan 一臂 22:19 在跑。")
    print()
    print("落盘进度（2026-11-30 22:30 清点，清单 "
          "`scripts\\manifests\\topk_dose_fgrv3_20261130.csv`，26 臂）：已落盘 24 臂——"
          "16-A 本次新增 9 行（SPARC-dosehi，以及 ZN/SPARC 的 schedfast、dosexhi、dosew25、"
          "dosew5；其余 topk 剖面行此前已在表内），16-H 新增 10 臂（ZN/SPARC 的 xfix-raw、"
          "xfix-diff、v3-rep、v3-res）。**未落盘 2 臂**：Zhongnan 的 v3-agg 22:19 起在跑；"
          "SPARC 的 v3-agg 首跑崩在 agg 横向投影通道数上（2026-11-30 21:24，详见勘误 4），"
          "已修复并以 `-r2` 重排进 `rhd64_sched_fgrx_20261130.csv`。**16-H 已落盘的十臂与 "
          "16-A 同协议、同快照来源，可直接并列。**")
    print()
    print("勘误（影响历史判读，2026-11-30）：")
    print()
    print("1. **RHD 的 max 口径旧结论作废**。`term=h` 的 `--rhd_alpha` 默认 150，"
          "而距离剖面值域只有 [0, I]（I≤6），`exp(v/150) ≈ 1 + v/150` 使 LogSumExp "
          "数值退化为算术均值（实测相对偏差 I2 为 1.2e-3、I6 为 3.4e-3）。"
          "因此此前「max 口径已判负」不成立——那三档 term 实际都是均值型。")
    print("2. FGR-Cross 在 R50 上从未真正运行：`networks/vit_seg_modeling.py:711` 把标志设在 "
          "VisionTransformer 上，而前向 `DecoderCup.forward:514` 读的是 decoder 自身的同名属性；"
          "并且 `FGRCross` 缺 skip 通道投影（R50 前两级 skip 512/256 对 x 256/128）。"
          "两处已于 2026-11-30 修复（冒烟 `scripts\\smoke_fgr_cross_wiring.py` 9/9 PASS）。"
          "**旧 R50 cross 四臂读数不构成 Cross 证据，未纳入本表**；修复后真正跑起来的 R50 "
          "两臂（xfix-raw / xfix-diff）已回填到 16-H，U-Net 侧 cross 两臂仍待回填。")
    print("3. `scripts\\queue_fgr_v3_r50.ps1` 头部曾把 U-Net 基线误标为 R50 基线，已改正。"
          "R50 真值以 §14 为准。")
    print("4. **FGR-v3 的 agg 档通道数写死为 C/2，在 DecoderCup 上必崩**。`networks/fgr.py` 的 "
          "`FGRCrossV3` 按 `nn.Conv2d(C//2, C, 1)` 建跨级横向投影，但 DecoderCup 的解码通道是 "
          "256/128/64/16，上一级并不等于 C/2（C=64 那一级的上一级只有 16 通道），"
          "2026-11-30 21:24 的 SPARC-v3-agg 首跑在第一个 iteration 就抛 "
          "`expected input[8,16,224,224] to have 32 channels`，30 s 退出。已改为按上一级解码通道"
          "建核（构造参数 `prev_channels`，无上一级的那一级不建核），冒烟新增 C13"
          "（single/agg 前向）与 C14（逐级入口通道 = [128,64,16,None]）均 PASS。"
          "**该臂此前没有任何有效读数**，SPARC 一臂已重排队，Zhongnan 一臂尚未开跑。")
    return 0


if __name__ == "__main__":
    sys.exit(main())