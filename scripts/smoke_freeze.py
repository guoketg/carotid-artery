"""冻结档冒烟（CPU，不占卡）：验证前缀分类、梯度落点、BN 冻结、阶段一权重兼容。

跑法：venv\\Scripts\\python.exe scripts\\smoke_freeze.py
"""
import os
import sys
import glob
import json
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.set_num_threads(4)

from networks.unet import PlainUNet
from trainer import apply_freeze, train_mode, sync_frozen_eval, _FREEZE_PREFIX, \
    _FREEZE_SPECS, _freeze_group, _freeze_host

ROOT = r"E:\mkl\code\python_code\model\TU_Carotid224"
BASE_R50_ZN = "TU_pretrain_R50-ViT-B_16_skip3_vitL0_epo100_bs8_lr0.0001_224_s42_Zhongnan_lbcedicesum_a0rec_adamw_clip1"
CROSS_R50_ZN = "TU_pretrain_R50-ViT-B_16_skip3_vitL0_epo100_bs8_lr0.0001_224_s42_Zhongnan_fgrc_lbcedicesum_a0rec_adamw_clip1"
BASE_UNET_SPARC = "TU_pretrain_R50-ViT-B_16_skip3_epo100_bs8_lr0.0001_224_s42_SPARC_lbcedicesum_punet_a0rec_adamw_clip1"
CROSS_UNET_SPARC = "TU_pretrain_R50-ViT-B_16_skip3_epo100_bs8_lr0.0001_224_s42_SPARC_fgrc_lbcedicesum_punet_a0rec_adamw_clip1"

ok = fail = 0


def check(name, cond, extra=""):
    global ok, fail
    if cond:
        ok += 1
        print("PASS  %s %s" % (name, extra))
    else:
        fail += 1
        print("FAIL  %s %s" % (name, extra))


def find_ckpt(d):
    p = os.path.join(ROOT, d, "best_model.pth")
    return p if os.path.isfile(p) else None


def load_sd(p):
    sd = torch.load(p, map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}


# ---------- 1. PlainUNet：分类 + 梯度落点 ----------
net = PlainUNet(in_channels=1, num_classes=2, base_channel=64,
                fgr=True, fgr_pos="dec", fgr_cross=True)
check("host 识别 = plain_unet", _freeze_host(net) == "plain_unet")

total = sum(p.numel() for p in net.parameters())
gw = sum(p.numel() for n, p in net.named_parameters() if n.startswith("fgr_modules."))

for spec in _FREEZE_SPECS:
    net2 = PlainUNet(in_channels=1, num_classes=2, base_channel=64,
                     fgr=True, fgr_pos="dec", fgr_cross=True)
    stats, trainable = apply_freeze(net2, spec)
    check("spec=%s 无未分类参数" % spec, "other" not in stats)
    groups = set(_FREEZE_SPECS[spec])
    if spec == "fgr":
        check("spec=fgr 可训练 == 改写器", trainable == gw,
              "(%d vs %d)" % (trainable, gw))
    if spec == "fgr_dec":
        check("spec=fgr_dec 可训练 > 改写器", trainable > gw * 2,
              "(%d vs %d)" % (trainable, gw))
    # BN 冻结：train_mode 之后，冻结组的 BN 必须是 eval
    train_mode(net2)
    fps = [n for n, p in net2.named_parameters() if p.requires_grad]
    frozen_bn = [m for n, m in net2.named_parameters() if not m.requires_grad]
    check("spec=%s 可训练张量非空" % spec, len(fps) > 0, "(%d 个)" % len(fps))
    # 前向 + 反向
    x = torch.randn(1, 1, 224, 224)
    out = net2(x)
    loss = out.pow(2).mean()
    loss.backward()
    bad = [n for n, p in net2.named_parameters()
           if p.requires_grad and (p.grad is None)]
    leaked = [n for n, p in net2.named_parameters()
              if (not p.requires_grad) and (p.grad is not None and p.grad.abs().sum() > 0)]
    check("spec=%s 可训练参数都拿到梯度" % spec, not bad, str(bad[:2]))
    check("spec=%s 冻结参数梯度为空" % spec, not leaked, str(leaked[:2]))
    if spec == "fgr":
        # PlainUNet 的 _PlainDoubleConv 带 BN（18 个），所以 BN 漂移在弱骨干上同样存在
        n_bn = sum(1 for m in net2.modules() if isinstance(m, torch.nn.BatchNorm2d))
        bn_frozen = [m for m in net2.modules()
                     if isinstance(m, torch.nn.BatchNorm2d) and not m.training]
        check("spec=fgr 冻结后全部 BN 已切 eval",
              n_bn > 0 and len(bn_frozen) == n_bn,
              "(%d/%d BN)" % (len(bn_frozen), n_bn))
        # 一次前向后，冻结 BN 的 running_var 必须逐位不变
        bns = [m for m in net2.modules()
               if isinstance(m, torch.nn.BatchNorm2d)]
        snap = bns[0].running_var.clone()
        net2(torch.randn(1, 1, 224, 224))
        check("spec=fgr 冻结 BN 的 running_var 不动",
              torch.equal(snap, bns[0].running_var),
              "(training=%s)" % bns[0].training)
        import torch.nn as nn
        probe = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.BatchNorm2d(4))
        for _m in probe:
            for p in _m.parameters():
                p.requires_grad_(False)
        probe.train()
        sync_frozen_eval(probe)
        check("sync_frozen_eval 把冻结 BN 置 eval", probe[1].training is False)

# ---------- 2. R50 宿主：用真实 checkpoint 的键空间验证分类 ----------
for tag, d in (("R50×ZN-cgrc", CROSS_R50_ZN), ("UNet×SPARC-cgrc", CROSS_UNET_SPARC)):
    p = find_ckpt(d)
    if p is None:
        check("%s checkpoint 存在" % tag, False, d)
        continue
    sd = load_sd(p)
    host = "r50" if any(k.startswith("decoder.fgr_all.") for k in sd) else "plain_unet"
    pm = _FREEZE_PREFIX[host]
    grp = {}
    unknown = []
    for k in sd:
        g = _freeze_group(k, pm)
        if g == "other":
            unknown.append(k)
        grp[g] = grp.get(g, 0) + sd[k].numel()
    check("%s 键空间无未分类" % tag, not unknown, str(unknown[:3]))
    check("%s 有 rewrite 组" % tag, grp.get("rewrite", 0) > 0,
          "(%d 参数)" % grp.get("rewrite", 0))
    print("      %s 组参数：%s" % (tag, json.dumps(grp, ensure_ascii=False)))

# ---------- 3. 阶段一 → 阶段二 的权重兼容（ROST 的核心前提）----------
for tag, base_d, cross_d in (("R50×ZN", BASE_R50_ZN, CROSS_R50_ZN),
                             ("UNet×SPARC", BASE_UNET_SPARC, CROSS_UNET_SPARC)):
    pb, pc = find_ckpt(base_d), find_ckpt(cross_d)
    if not (pb and pc):
        check("%s 两代 checkpoint 齐全" % tag, False)
        continue
    sb, sc = load_sd(pb), load_sd(pc)
    join = set(sc) - set(sb)      # 基线里没有的键 = 改写器
    lost = set(sb) - set(sc)      # 交叉臂里消失的键 = 结构变动（应为空）
    is_fgr = lambda k: ("fgr_modules." in k or "fgr_all." in k)
    check("%s 基线→交叉 只多出改写器键" % tag,
          all(is_fgr(k) for k in join) and not lost,
          "(多 %d 键，少 %d 键)" % (len(join), len(lost)))

# ---------- 4. R50 宿主：真建网 + 载阶段一 + 冻结档（端到端，CPU）----------
from networks.vit_seg_modeling import CONFIGS as CONFIGS_ViT_seg, VisionTransformer as ViT_seg

cfg = CONFIGS_ViT_seg["R50-ViT-B_16"]
cfg.n_classes = 2
cfg.patches.grid = (int(224 / 16), int(224 / 16))
cfg.transformer["num_layers"] = 0      # 对齐 --vit_layers 0：R50 + DecoderCup，不建 ViT 段
net_r = ViT_seg(cfg, img_size=224, num_classes=2, ddbe_level=0,
                fgr=True, fgr_pos="dec", fgr_cross=True)
check("R50 宿主识别 = r50", _freeze_host(net_r) == "r50")
tot_r = sum(p.numel() for p in net_r.parameters())
gw_r = sum(p.numel() for n, p in net_r.named_parameters()
           if n.startswith("decoder.fgr_all."))
print("      R50 全模型 %d / 改写器 %d = %.2f%%"
      % (tot_r, gw_r, 100.0 * gw_r / tot_r))

sd_b = load_sd(find_ckpt(BASE_R50_ZN))
miss, unexp = net_r.load_state_dict(sd_b, strict=False)
bad = [k for k in miss if not ("fgr_all." in k or "fgr_modules." in k)]
check("R50 载入阶段一只缺改写器键", not bad and not unexp,
      "(missing=%d, 非改写器=%d, unexpected=%d)" % (len(miss), len(bad), len(unexp)))

stats_r, train_r = apply_freeze(net_r, "fgr")
check("R50 spec=fgr 可训练 == 改写器", train_r == gw_r, "(%d vs %d)" % (train_r, gw_r))
check("R50 spec=fgr 无未分类参数", "other" not in stats_r)
train_mode(net_r)
nbn = sum(1 for m in net_r.modules() if isinstance(m, torch.nn.BatchNorm2d))
nbn_f = sum(1 for m in net_r.modules()
            if isinstance(m, torch.nn.BatchNorm2d) and not m.training)
check("R50 冻结档下全部 BN 切 eval", nbn > 0 and nbn_f == nbn,
      "(%d/%d BN)" % (nbn_f, nbn))

out_r = net_r(torch.randn(1, 1, 224, 224))
out_r.pow(2).mean().backward()
bad_g = [n for n, p in net_r.named_parameters() if p.requires_grad and p.grad is None]
leak_g = [n for n, p in net_r.named_parameters()
          if (not p.requires_grad) and p.grad is not None]
check("R50 可训练参数拿到梯度", not bad_g, str(bad_g[:2]))
check("R50 冻结参数无意外的梯度", not leak_g, str(leak_g[:2]))

print("\n===== %d PASS / %d FAIL =====" % (ok, fail))
sys.exit(0 if fail == 0 else 1)
