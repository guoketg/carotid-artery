import argparse
import csv
import functools
import logging
import math
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from tqdm import tqdm
from utils import DiceLoss, open_summary_writer, makedirs_long, active_boundary_loss
from torchvision import transforms
from metrics_carotid import original_grid_pair

def _worker_init(worker_id, seed):
    # 必须是模块级函数，Windows spawn 下才能被序列化到子进程
    random.seed(seed + worker_id)


def _primary_out(outputs):
    """统一取主输出：FDS 网络返回 {'out', 'aux'}；XNet 返回 (logits_lf, logits_hf)
    双输出，评估/可视化统一取低频主支；单输出网络原样返回。"""
    if isinstance(outputs, dict):
        return outputs['out']
    return outputs[0] if isinstance(outputs, (tuple, list)) else outputs


def bce_dice_sum_parts(out, label):
    """A0 基础项（BCEWithLogits + soft Dice 各 1.0 相加）的拆分实现。

    2026-11-21 抽出为模块级函数：`--loss bce_dice_sum`（A0 基线）与
    `--loss rhd --rhd_base bce_dice_sum`（A0 基础 + 区域 HD 项）必须共用同一段算式，
    否则「基线 → +RHD」就不是单变量。返回 (总损失, bce 分项, dice 分项)。
    """
    logit = out[:, 1] - out[:, 0]
    tgt = label.float()
    if tgt.dim() == 4:
        tgt = tgt[:, 0]
    l_bce = F.binary_cross_entropy_with_logits(logit, tgt)
    prob = torch.sigmoid(logit)
    dims = tuple(range(1, prob.ndim))
    inter = (prob * tgt).sum(dim=dims)
    denom = prob.sum(dim=dims) + tgt.sum(dim=dims)
    dice = (2.0 * inter + 1e-6) / (denom + 1e-6)
    l_dice = 1.0 - dice.mean()
    return l_bce + l_dice, l_bce, l_dice


def tail_cvar_case_loss(per, valid, cases, bank, q=0.2, ema=0.9):
    """病例级 CVaR 聚合（Tail-CVaR 的核心，2026-12-05）。

    per:   (B,) 逐病例距离剖面标量（可微）
    valid: (B,) 非空 GT 掩码
    cases: 当前 batch 的病例名
    bank:  {case: per-case loss EMA}，跨 batch 稳定尾部阈值
    返回 (l_mean, l_tail, bank)。梯度只经由当前 batch 中位于尾部的病例回传；
    库内其它病例只参与确定 CVaR 分位阈值。
    """
    for i, c in enumerate(cases):
        if float(valid[i]) == 0.0:
            continue
        v = float(per[i].detach())
        old = bank.get(c, None)
        bank[c] = v if old is None else ema * old + (1.0 - ema) * v
    l_mean = (per * valid).sum() / valid.sum().clamp(min=1.0)
    if not bank:
        return l_mean, l_mean, bank
    vals = torch.tensor(list(bank.values()), device=per.device, dtype=per.dtype)
    kk = max(1, int(round(vals.numel() * q)))
    eta = torch.topk(vals, kk).values.min()
    mask = ((per.detach() >= eta) & (valid > 0)).float()
    if float(mask.sum()) == 0.0:
        mask = ((per.detach() >= per.detach().max()) & (valid > 0)).float()
    l_tail = (per * mask).sum() / mask.sum().clamp(min=1.0)
    return l_mean, l_tail, bank


def rhdcvar_seg_loss_parts(out, label, w_in=0.65, w_far=0.07, iters=16, p=1.0, q=0.02):
    """`--loss rhdcvar` 的算式（2026-11-29，供冒烟逐位校验）。

    按距离轴分工：0~I 由 RHD 的 tail 剖面负责（d+ 在 I 处截断、窗口外梯度为 0），
    >I 由 CVaR 负责（距离整体减 I 后 clamp 到 0，只用超出窗口的错误）。
    返回 (total, l_ce, l_dice, l_in, l_far)。
    """
    from utils import regional_hd_loss, cvar_distance_tail_loss
    l_main, l_ce, l_dice = bce_dice_sum_parts(out, label)
    l_in = regional_hd_loss(out, label, term='sym', iters=int(iters),
                            profile='tail', p=float(p))
    l_far = cvar_distance_tail_loss(out, label, q=float(q), d_offset=float(iters))
    return l_main + w_in * l_in + w_far * l_far, l_ce, l_dice, l_in, l_far


def cvartail_seg_loss_parts(out, label, base='ce_dice', tl_w=0.1, tl_q=0.1,
                            tl_area_w=0.05, ce_loss=None, dice_loss=None):
    """`--loss cvartail` 的算式（2026-11-29 抽出，供冒烟脚本逐位校验）。

    base='ce_dice'      → 0.5CE + 0.5Dice + A·area + w·CVaR（历史 200ep 口径，逐位不变）
    base='bce_dice_sum' → A0 基线（BCEWithLogits + soft Dice 各 1.0）+ A·area + w·CVaR
    两种基础项之间只差基础项本身，保证「A0 基线 → +cvartail」是单变量
    （与 `--rhd_base` / `--bl_base` 同一套处理方式）。

    CVaR 项本身仍按 q 取 top-k：k = round(H·W·q)，逐切片取 e 最大的 k 个像素取均值，
    q=0.1 时 k≈5018/切片，q 越小越接近「只罚最远那批」。
    """
    from utils import cvar_distance_tail_loss, area_consistency_loss
    if base == 'bce_dice_sum':
        l_main, l_ce, l_dice = bce_dice_sum_parts(out, label)
    else:
        l_ce = ce_loss(out, label[:].long())
        l_dice = dice_loss(out, label, softmax=True)
        l_main = 0.5 * l_ce + 0.5 * l_dice
    l_cvar = cvar_distance_tail_loss(out, label, q=tl_q)
    return (l_main + tl_area_w * area_consistency_loss(out, label) + tl_w * l_cvar,
            l_ce, l_dice, l_cvar)


def boundary_seg_loss_parts(out, label, base, boundary, bl_w, ce_loss, dice_loss):
    """`--loss boundary` 的算式（2026-11-27 抽出，供冒烟脚本逐位校验）。

    base='ce_dice'      → 0.5CE + 0.5Dice（历史 200ep 口径）
    base='bce_dice_sum' → A0 基线（BCEWithLogits + soft Dice 各 1.0）
    两种基础项都只加 bl_w·Boundary，保证「A0 基线 → +Boundary」是单变量。
    """
    if base == 'bce_dice_sum':
        l_main, l_ce, _ = bce_dice_sum_parts(out, label)
    else:
        l_ce = ce_loss(out, label[:].long())
        l_main = 0.5 * l_ce + 0.5 * dice_loss(out, label, softmax=True)
    return l_main + bl_w * boundary(out, label), l_ce


def bw_ce_dice_parts(out, label, ce_bw, dice_loss):
    """A0 基础项的边界带加权版（2026-12-01，split 之上验证损失用）。

    `--loss bw_ce_dice` 与 `--loss rhd --rhd_base bw_ce_dice` 共用这一段算式：
    CE 逐像素权重 = 1 + λ·band（band 由 GT 膨胀−腐蚀差加宽 ±radius 像素），
    Dice 与 A0 完全相同，两项各 1.0。二分类下 softmax CE 的逐像素均值与
    BCEWithLogits 的均值同量纲，所以相对 A0 基线是单变量（只多了 CE 的边界带加权）。
    返回 (总损失, ce 分项, dice 分项)。
    """
    l_ce = ce_bw(out, label.long())
    l_dice = dice_loss(out, label, softmax=True)
    return l_ce + l_dice, l_ce, l_dice


def boundary_weight_at(epoch, max_epoch, sched='const', w0=0.0, w1=5.0,
                       start=0.0, frac=0.7):
    """Boundary 项的动态权重 w_B(t)（2026-11-27，导师要求「起始小、末段大」）。

    sched='const'  → 恒定 w1（历史口径，逐位不变）
    sched='linear' → 从 start 起、在 frac 比例的 epoch 内 w0→w1 线性升，之后保持 w1
    sched='cosine' → 同上但用 0.5(1−cos πu) 的余弦形状
    epoch 与 max_epoch 都用 0 起的编号；u = clip((t−start)/frac, 0, 1)。
    """
    if sched == 'const':
        return float(w1)
    t = float(epoch) / max(1.0, float(max_epoch) - 1.0)
    u = (t - float(start)) / max(1e-6, float(frac))
    u = min(1.0, max(0.0, u))
    if sched == 'cosine':
        u = 0.5 * (1.0 - math.cos(math.pi * u))
    return float(w0) + (float(w1) - float(w0)) * u


def _sdf_target(label, tau=12.0):
    """由 GT 掩膜逐样本算带符号距离场（像素单位，内部为正），裁剪到 ±tau。

    只依赖"GT 是二值掩膜"这一件事：没有面积/形状/尺度等群体统计量，换数据集不用改参数。
    224² 的欧氏距离变换每样本约 1 ms，CPU 上算（batch 4 可忽略）。
    """
    from scipy import ndimage as ndi
    m = (label.detach().cpu().numpy() > 0)
    out = np.empty(m.shape, dtype=np.float32)
    for i in range(m.shape[0]):
        if not m[i].any():
            # GT 全空时"到最近前景的距离"未定义（scipy 会返回全 1，clip 后变成 -1），
            # 统一取 -tau：窄带为空，该样本的几何场项贡献 0，不引入假的 -1 目标
            out[i] = -tau
            continue
        d = ndi.distance_transform_edt(m[i]) - ndi.distance_transform_edt(~m[i])
        out[i] = np.clip(d, -tau, tau)
    return torch.from_numpy(out)


class WeaveSegFiveTermLoss(nn.Module):
    """WeaveSeg（ICCV 2025）Eq.(12) 的五项损失，权重取论文的经验值 1.0/0.5/0.5/0.3/1.0：

        L = 1.0·L_mask + 0.5·L_fg + 0.5·L_bg + 0.3·L_tri + 1.0·L_uncert

    逐项对应关系（论文原文位置见 docs/papers_txt/...WeaveSeg...txt L437–443）：
      - L_mask：主分割 BCE；
      - L_fg / L_bg：只在前景 / 背景像素上取的 BCE（论文里是 Sf、Sb 两个辅助前景背景预测，
        本项目网络只有一个输出，故按区域切分主预测来等价实现）；
      - L_tri：三项分解（内部 / 边界带 / 背景）的软标签 BCE，边界带目标取 0.5；
      - L_uncert：Eq.(11) 的 MSE(Su, U*)，Su 由 1×1 头在 logits 上预测，U* 由 GT 边界生成。

    **两处必须标注的还原缺口**（正文没有给公式，细节在补充材料，本项目只有正文）：
      1. L_tri 的具体形式论文只写了 "trilateral decomposition-inspired loss"，未给公式，
         这里用"内部=1 / 边界带=0.5 / 背景=0"的三值软标签 BCE 作为可复现的替代；
      2. 目标不确定图 U* 的生成只在 Figure 4 的图注里描述（GT → 灰度三值图 → 梯度幅值 →
         腐蚀/膨胀 → 不确定性行为图），无公式，这里用 7×7 均值池化后的 `1-|2b-1|`
         实现：b 是局部前景比例，边界处 b≈0.5 故 U*≈1，前景内部/背景 U*≈0。

    另外注意：论文只用 BCE、不含 Dice；本项目 §0 是 0.5CE+0.5Dice，所以本损失与
    ce_dice 的差异同时包含"换损失族"与"加四项"，作对比时要按这两点解释。
    """

    def __init__(self, lam_mask=1.0, lam_fg=0.5, lam_bg=0.5, lam_tri=0.3,
                 lam_uncert=1.0, band=5, blur=7):
        super(WeaveSegFiveTermLoss, self).__init__()
        self.lam_mask = lam_mask
        self.lam_fg = lam_fg
        self.lam_bg = lam_bg
        self.lam_tri = lam_tri
        self.lam_uncert = lam_uncert
        self.band = band
        self.blur = blur
        self.bce = nn.BCEWithLogitsLoss(reduction='none')
        # Su 的 1×1 头；挂在损失侧，避免污染模型 state_dict（下游 eval 直接 load 不受影响）。
        # 零初始化：起步 Su≡0.5，梯度不回灌主干，先让头自己学会边界，避免 λ=1 的不确定项
        # 在训练初期用随机头的噪声污染分割梯度。
        self.unc_head = nn.Conv2d(2, 1, kernel_size=1)
        nn.init.zeros_(self.unc_head.weight)
        nn.init.zeros_(self.unc_head.bias)

    def _targets(self, label):
        y = label.float()
        if y.dim() == 3:
            y = y.unsqueeze(1)
        k, p = self.band, self.band // 2
        outer = F.max_pool2d(y, k, 1, p)                      # 膨胀
        inner = -F.max_pool2d(-y, k, 1, p)                    # 腐蚀
        band = (outer - inner).clamp(0.0, 1.0)
        tri = y * (1.0 - band) + 0.5 * band                   # 内部 1 / 边界 0.5 / 背景 0
        kb = self.blur
        local = F.avg_pool2d(y, kb, 1, kb // 2)
        ustar = (1.0 - (2.0 * local - 1.0).abs()).clamp(0.0, 1.0)
        return y, outer, band, tri, ustar

    def forward(self, out, label, maps=None):
        """maps：weaveseg 网络返回的 {'sf','sb','su'} 三个上下文 logits。

        给 maps 时，L_fg / L_bg / L_uncert 作用在网络自己的解耦头上（论文口径）；
        不给时退化为旧口径（复用主预测 + 损失侧 1×1 头），供不带上下文头的
        网络（例如 unet --loss weave5）继续可用。
        """
        y, outer, band, tri, ustar = self._targets(label)
        logit = out[:, 1:2]
        pix = self.bce(logit, y)
        l_mask = pix.mean()
        bgw = 1.0 - outer
        if maps is not None:
            l_fg = (self.bce(maps['sf'], y) * y).sum() / y.sum().clamp(min=1.0)
            l_bg = (self.bce(maps['sb'], 1.0 - y) * bgw).sum() / bgw.sum().clamp(min=1.0)
            su = torch.sigmoid(maps['su'])
        else:
            l_fg = (pix * y).sum() / y.sum().clamp(min=1.0)
            l_bg = (pix * bgw).sum() / bgw.sum().clamp(min=1.0)
            su = torch.sigmoid(self.unc_head(out))
        l_tri = self.bce(logit, tri).mean()
        l_uncert = ((su - ustar) ** 2).mean()
        total = (self.lam_mask * l_mask + self.lam_fg * l_fg + self.lam_bg * l_bg
                 + self.lam_tri * l_tri + self.lam_uncert * l_uncert)
        return total, l_mask


class UncertaintyWeightedCEDice(nn.Module):
    """Kendall & Gal (CVPR'18) 同方差不确定性加权：把 CE / Dice 两项的权重也变成可学习量。

        L = 0.5·e^{-s_ce}·L_CE + 0.5·s_ce + 0.5·e^{-s_dice}·L_Dice + 0.5·s_dice

    其中 s = log σ² 是两个标量参数（初始 0）。初始 0 时 e^{-s}=1，等价于 §0 的
    0.5·CE + 0.5·Dice，因此与 ce_dice 的单变量差异就是"损失权重是否自适应"。
    注意：WMREN 原论文只给了固定的 0.4/0.6，没有不确定项，这是额外的对照实验。
    """

    def __init__(self, ce_loss, dice_loss):
        super(UncertaintyWeightedCEDice, self).__init__()
        self.ce_loss = ce_loss
        self.dice_loss = dice_loss
        self.log_var_ce = nn.Parameter(torch.zeros(()))
        self.log_var_dice = nn.Parameter(torch.zeros(()))

    def forward(self, out, label):
        l_ce = self.ce_loss(out, label[:].long())
        l_dice = self.dice_loss(out, label, softmax=True)
        loss = (0.5 * (torch.exp(-self.log_var_ce) * l_ce + self.log_var_ce)
                + 0.5 * (torch.exp(-self.log_var_dice) * l_dice + self.log_var_dice))
        return loss, l_ce


# ---------------------------------------------------------------------------
# 冻结档（2026-11-29）：训练阶段协议 —— 决定「谁承担梯度」，前向图一个字不改。
# 背景：主损失对四级改写项的梯度份额实测约 24 个百分点，其余被已饱和的语义
# 通路吃掉；ROST（Rewriter-Only Staged Training）就是把梯度集中到改写器。
# 分类只看参数名前缀，两个宿主各一套。**新增宿主必须在这里登记**，否则散落的
# 参数会落进 'other' 并被冻结（保守默认：宁可不训，也不要静默多训）。
_FREEZE_PREFIX = {
    'plain_unet': {
        'rewrite': ('fgr_modules.',),
        'enc':     ('l1_1.', 'l1_2.', 'l2_1.', 'l3_1.', 'l4_1.'),
        'dec':     ('d5_1.', 'd4_1.', 'd3_1.', 'd2_1.'),
        'head':    ('d1_2.',),
    },
    'r50': {
        # rewrite 必须排在 dec 之前：decoder.fgr_all.* 同时命中 'decoder.'，
        # 一旦 dec 先匹配，改写器会被算进解码器组，spec=fgr 就没有可训练参数
        'rewrite': ('decoder.fgr_all.',),
        'enc':     ('transformer.',),
        'dec':     ('decoder.',),
        'head':    ('segmentation_head.',),
    },
}

# 档位 = 可训练组；未列出的组一律冻结。dec 组在 R50 上含 fgr_all，
# 所以 rewrite 必须先匹配（_freeze_group 按 dict 顺序，rewrite 在 dec 之前）。
_FREEZE_SPECS = {
    'fgr':      ('rewrite',),
    'fgr_head': ('rewrite', 'head'),
    'fgr_dec':  ('rewrite', 'dec', 'head'),
    'fgr_enc':  ('rewrite', 'enc'),
    'dec':      ('dec', 'head'),
}


def _freeze_host(model):
    names = [n for n, _ in model.named_parameters()]
    if any(n.startswith('decoder.fgr_all.') for n in names):
        return 'r50'
    if any(n.startswith('fgr_modules.') for n in names):
        return 'plain_unet'
    if any(n.startswith('transformer.') for n in names):
        return 'r50'
    raise RuntimeError('冻结档不认识这个宿主：前几条参数名 = %s' % names[:3])


def _freeze_group(name, prefix_map):
    for grp, prefixes in prefix_map.items():
        if name.startswith(prefixes):
            return grp
    return 'other'


def apply_freeze(model, spec):
    """按档位设置 requires_grad，打印各组参数量与实际可训练比例。"""
    if spec not in _FREEZE_SPECS:
        raise ValueError('未知冻结档 %r，可选 %s' % (spec, sorted(_FREEZE_SPECS)))
    host = _freeze_host(model)
    prefix_map = _FREEZE_PREFIX[host]
    train_groups = set(_FREEZE_SPECS[spec])
    stats, trainable = {}, 0
    other_names = []
    for n, p in model.named_parameters():
        grp = _freeze_group(n, prefix_map)
        if grp == 'other':
            other_names.append(n)
        p.requires_grad_(grp in train_groups)
        stats[grp] = stats.get(grp, 0) + p.numel()
        if p.requires_grad:
            trainable += p.numel()
    total = sum(stats.values())
    print('[freeze] host=%s spec=%s 组统计(参数个数)=%s' % (host, spec, stats))
    print('[freeze] 可训练 %d / 全模型 %d = %.2f%%'
          % (trainable, total, 100.0 * trainable / max(total, 1)))
    if other_names:
        print('[freeze] 警告：%d 个参数没被分类（会被冻结），前几条 = %s'
              % (len(other_names), other_names[:3]))
    if trainable == 0:
        raise RuntimeError('[freeze] 该档位没有可训练参数，检查前缀表')
    model._freeze_active = True
    return stats, trainable


def sync_frozen_eval(model):
    """把「整棵子树都已冻结」的叶子模块切到 eval，冻结 BN 的 running stats。

    必须在每次 model.train() 之后调用：BN 统计量只在 forward 且 training=True
    时更新，所以一次 blanket train() 就会把冻结的 BN 拉回可更新状态。
    """
    for m in model.modules():
        ps = list(m.parameters(recurse=False))
        if ps and not any(p.requires_grad for p in ps):
            m.eval()


def train_mode(model):
    """训练态入口：train() 之后按冻结表修正 eval，替代裸 model.train()。"""
    model.train()
    if getattr(model, '_freeze_active', False):
        sync_frozen_eval(model)


@torch.no_grad()
def _eval_test(model, testloader, root_path):
    """在测试集上逐样本计算四项指标，返回 (records, summary)"""
    from metrics_carotid import compute_case_metrics, original_grid_pair, summarize
    was_training = model.training
    model.eval()
    records = []
    for batch in testloader:
        logits = _primary_out(model(batch['image'].cuda()))
        pred = torch.argmax(logits, dim=1).cpu().numpy()[0]
        pred_o, gt_o, spacing = original_grid_pair(pred, root_path, batch['case'][0])
        record = compute_case_metrics(pred_o, gt_o, spacing=spacing)
        record['case'] = batch['case'][0]
        records.append(record)
    if was_training:
        train_mode(model)
    return records, summarize(records)


def _check_finite_or_skip(loss, nan_streak, nan_patience, step_no):
    """NaN/Inf 守卫：判断本步损失是否有限，返回 (是否跳过该步, 新的连续非有限计数)。

    背景：2026-11-16 的 unet_sdfaux_cons_ds 臂在 iter 3136（约 ep36）起出现间歇 nan，
    ep75 起 test curve 一直 dice=0.00% 挂到 ep200，脚本仍 exit 0 并落盘 epoch_199.pth，
    属于「队列只认 exit_code」的静默污染。本守卫把这种情况在训练侧拦掉：
    单步非有限 → 跳过该步（清空已累积梯度、不计 iter、不更新 LR/权重）；
    连续 nan_patience 步仍非有限 → 抛 RuntimeError，让进程以非零码退出。
    """
    if bool(torch.isfinite(loss).all()):
        return False, 0
    streak = nan_streak + 1
    logging.warning('iteration %d : non-finite loss (streak %d/%d), skip step'
                    % (step_no, streak, nan_patience))
    if streak >= nan_patience:
        raise RuntimeError('连续 %d 步出现非有限损失，中止训练以防 NaN 权重落盘'
                           % nan_patience)
    return True, streak


def trainer_synapse(args, model, snapshot_path):
    from datasets.dataset_synapse import Synapse_dataset, RandomGenerator
    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size * args.n_gpu
    # max_iterations = args.max_iterations
    if args.dataset == 'Carotid':
        from datasets.dataset_carotid import CarotidDataset
        split_dir = os.path.join(args.list_dir, args.subset)
        sw_mode = getattr(args, 'sw_mode', '')
        weight_file = None
        if sw_mode:
            weight_file = (getattr(args, 'sw_file', '') or
                           os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs', 'analysis',
                                        'sample_weights_%s_%s.csv' % (args.subset, sw_mode)))
            if not os.path.isfile(weight_file):
                raise FileNotFoundError('样本权重表不存在: %s（先跑 scripts/build_sample_weights.py）'
                                        % weight_file)
        db_train = CarotidDataset(root=args.root_path, list_file=os.path.join(split_dir, "train.txt"),
                                  split="train", img_size=args.img_size,
                                  gamma_aug=bool(getattr(args, 'gamma_aug', 0)),
                                  weight_file=weight_file,
                                  scale_jitter=float(getattr(args, 'scale_jitter', 0.0)),
                                  align_proto=bool(getattr(args, 'align_proto', 0)),
                                  a0_proto=bool(getattr(args, 'a0_prep', 0)))
        test_set = CarotidDataset(root=args.root_path, list_file=os.path.join(split_dir, "test.txt"),
                                  split="test", img_size=args.img_size,
                                  align_proto=bool(getattr(args, 'align_proto', 0)),
                                  a0_proto=bool(getattr(args, 'a0_prep', 0)))
        testloader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=args.num_workers,
                                persistent_workers=args.num_workers > 0,
                                prefetch_factor=2 if args.num_workers > 0 else None)
        curve_path = os.path.join(snapshot_path, 'test_curve.csv')
        curve_rows = []
        # 2026-11-21：验证集 + best-val 选模。仅在 --select_val 1 且该子集存在 val.txt 时启用，
        # 默认关（历史臂没有 val，行为逐位不变）。
        valloader = None
        val_features = []
        val_curve_path = os.path.join(snapshot_path, 'val_curve.csv')
        best_val_dice, best_val_epoch = -1.0, -1
        if int(getattr(args, 'select_val', 0)):
            val_list = os.path.join(split_dir, "val.txt")
            if not os.path.isfile(val_list):
                raise FileNotFoundError('--select_val 1 但没有验证集清单: %s' % val_list)
            val_set = CarotidDataset(root=args.root_path, list_file=val_list,
                                     split="val", img_size=args.img_size,
                                     augment=False,
                                     align_proto=bool(getattr(args, 'align_proto', 0)),
                                     a0_proto=bool(getattr(args, 'a0_prep', 0)))
            # 2026-11-21：val 每 epoch 都跑一次，原来每次迭代都要 spawn 一个新 worker、
            # 重新装列表里的切片，GPU 在 epoch 尾部空转 3–6 秒。persistent_workers 让 worker
            # 跨 epoch 常驻，prefetch_factor=2 让它提前取下一张；num_workers 仍保持 1。
            valloader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=args.num_workers,
                                   persistent_workers=args.num_workers > 0,
                                   prefetch_factor=2 if args.num_workers > 0 else None)
            logging.info('val split: %d slices (%s)' % (len(val_set), val_list))
    else:
        testloader = None
        curve_path = None
        db_train = Synapse_dataset(base_dir=args.root_path, list_dir=args.list_dir, split="train",
                                   transform=transforms.Compose(
                                       [RandomGenerator(output_size=[args.img_size, args.img_size])]))
    print("The length of train set is: {}".format(len(db_train)))

    trainloader = DataLoader(db_train, batch_size=batch_size, shuffle=True, num_workers=args.num_workers,
                             pin_memory=True, persistent_workers=args.num_workers > 0,
                             prefetch_factor=2 if args.num_workers > 0 else None,
                             drop_last=(len(db_train) % batch_size == 1),
                             worker_init_fn=functools.partial(_worker_init, seed=args.seed))
    if args.n_gpu > 1:
        model = nn.DataParallel(model)
    train_mode(model)
    # 冻结档：可训练参数进优化器，lr 走 --freeze_lr（只训小模块时用大学习率）
    freeze_spec = str(getattr(args, 'freeze', 'none') or 'none')
    if freeze_spec != 'none':
        base_lr = float(getattr(args, 'freeze_lr', 1e-3))
        cur = [n for n, p in model.named_parameters() if p.requires_grad]
        logging.info('[freeze] spec=%s 生效：base_lr=%.1e，可训练张量 %d 个'
                     % (freeze_spec, base_lr, len(cur)))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss(num_classes)
    use_domain_loss = bool(getattr(args, 'domain_loss', 0))
    loss_name = getattr(args, 'loss', 'ce_dice')
    # 2026-12-05：病例级尾部风险的跨 batch 状态（当前 batch 的 case 名 + per-case EMA 记忆库）
    tail_state = {'cases': None, 'bank': {}}
    aux_loss = None
    main_bl_w = float(getattr(args, 'main_bl_w', 0.0))
    main_bl = None
    if main_bl_w > 0:
        from utils import BoundaryLoss
        main_bl = BoundaryLoss()
    if use_domain_loss:
        from utils import BoundaryWeightedCELoss, area_consistency_loss, far_fp_loss
        ce_bw = BoundaryWeightedCELoss(lam=float(getattr(args, 'dl_lambda', 3.0)),
                                       radius=int(getattr(args, 'dl_radius', 2)))
        dl_area_w = float(getattr(args, 'dl_area_w', 0.05))
        dl_far_w = float(getattr(args, 'dl_far_w', 0.1))
        dl_margin = int(getattr(args, 'dl_margin', 10))

        def seg_loss(out, label):
            """领域适配：边界带加权 CE + Dice + 面积一致性 + 远处假阳性惩罚。"""
            l_ce = ce_bw(out, label.long())
            l_dice = dice_loss(out, label, softmax=True)
            l_area = area_consistency_loss(out, label)
            l_fp = far_fp_loss(out, label, margin=dl_margin)
            return (0.5 * l_ce + 0.5 * l_dice + dl_area_w * l_area
                    + dl_far_w * l_fp), l_ce
    elif loss_name == 'bce_wiou':
        from utils import BCEWIoULoss
        bce_wiou = BCEWIoULoss()

        def seg_loss(out, label):
            """Syn-Net 口径：mean(BCE + weighted IoU)，主输出与三级 FDS 共用。"""
            return bce_wiou(out, label), torch.zeros((), device=label.device)
    elif loss_name == 'focal':
        from utils import FocalLoss
        focal = FocalLoss()

        def seg_loss(out, label):
            """损失基线：0.5·Focal(γ=2,α=0.25) + 0.5·Dice。"""
            return (0.5 * focal(out, label) + 0.5 * dice_loss(out, label, softmax=True),
                    torch.zeros((), device=label.device))
    elif loss_name == 'tversky':
        from utils import TverskyLoss
        tversky = TverskyLoss()

        def seg_loss(out, label):
            """损失基线：Tversky(α=0.3,β=0.7) 单独使用（自身已含区域重合）。"""
            return tversky(out, label), torch.zeros((), device=label.device)
    elif loss_name == 'boundary':
        from utils import BoundaryLoss
        boundary = BoundaryLoss()
        bl_w = float(getattr(args, 'bl_w', 5.0))
        bl_base = str(getattr(args, 'bl_base', 'ce_dice'))
        # 2026-11-27 动态权重（导师要求：起始小、末段大）
        bl_state = {
            'w': bl_w,
            'sched': str(getattr(args, 'bl_sched', 'const')),
            'w0': float(getattr(args, 'bl_w0', 0.0)),
            'w1': float(getattr(args, 'bl_w1', bl_w)),
            'start': float(getattr(args, 'bl_ramp_start', 0.0)),
            'frac': float(getattr(args, 'bl_ramp_frac', 0.7)),
        }

        def seg_loss(out, label):
            """基础项（ce_dice / bce_dice_sum）+ w_B(t)·Boundary（Kervadec 距离图加权）。"""
            return boundary_seg_loss_parts(out, label, bl_base, boundary, bl_state['w'],
                                           ce_loss, dice_loss)
    elif loss_name == 'farfp':
        from utils import far_fp_loss
        far_w = float(getattr(args, 'far_w', 0.1))
        far_margin = int(getattr(args, 'far_margin', 10))

        def seg_loss(out, label):
            """损失改进 A：0.5CE+0.5Dice + far_w·远处假阳性项（单独归因 HD 尾部）。"""
            l_ce = ce_loss(out, label[:].long())
            return (0.5 * l_ce + 0.5 * dice_loss(out, label, softmax=True)
                    + far_w * far_fp_loss(out, label, margin=far_margin)), l_ce
    elif loss_name == 'cvartail':
        tl_w = float(getattr(args, 'tl_w', 0.1))
        tl_q = float(getattr(args, 'tl_q', 0.1))
        tl_area_w = float(getattr(args, 'tl_area_w', 0.05))
        # 基础项口径（2026-11-29）：ce_dice = 历史 0.5CE+0.5Dice；
        # bce_dice_sum = A0 口径（BCE+Dice 各 1.0），用于「A0 基线 → +cvartail」单变量对照
        tl_base = getattr(args, 'tl_base', 'ce_dice')

        def seg_loss(out, label):
            """距离尾部 + 面积一致性：基础项 + 面积项 + CVaR_q(距离加权不一致)。"""
            total, l_ce, l_dice, l_cvar = cvartail_seg_loss_parts(
                out, label, base=tl_base, tl_w=tl_w, tl_q=tl_q,
                tl_area_w=tl_area_w, ce_loss=ce_loss, dice_loss=dice_loss)
            # 分项打点（与 rhd 同口径）：尾部项随训练衰减多少，是判断剂量够不够的直接证据
            seg_loss.parts = (l_ce.detach(), l_dice.detach(), l_cvar.detach())
            return total, l_ce
        seg_loss.parts = None
    elif loss_name == 'rhd':
        # #82 区域 Hausdorff 距离损失（官方实现 lisaGUZZI/HD-Loss 的 LAHsymLoss 2D 版）
        from utils import regional_hd_loss
        rhd_term = getattr(args, 'rhd_term', 'sym')
        rhd_w = float(getattr(args, 'rhd_w', 0.5))
        rhd_iters = int(getattr(args, 'rhd_iters', 6))
        rhd_alpha = float(getattr(args, 'rhd_alpha', 150.0))
        # 2026-11-30 权重时程（用户要求「起始小、末段大」）：复用 boundary 的同一套曲线，
        # 每 epoch 更新一次，闭包里的 seg_loss 直接读到 rhd_state['w']。
        rhd_state = {
            'w': rhd_w,
            'sched': str(getattr(args, 'rhd_sched', 'const')),
            'w0': float(getattr(args, 'rhd_w0', 0.0)),
            'w1': (rhd_w if float(getattr(args, 'rhd_w1', -1.0)) < 0
                   else float(args.rhd_w1)),
            'start': float(getattr(args, 'rhd_ramp_start', 0.0)),
            'frac': float(getattr(args, 'rhd_ramp_frac', 0.7)),
        }
        # 基础项口径：ce_dice（历史 0.5CE+0.5Dice）/ bce_dice_sum（A0，2026-11-21 起）
        # bw_ce_dice（2026-12-01）：A0 基础项 + GT 边界带加权 CE（单变量，split 之上验损失用）
        rhd_base = getattr(args, 'rhd_base', 'ce_dice')
        ce_bw = None
        if rhd_base == 'bw_ce_dice':
            from utils import BoundaryWeightedCELoss
            ce_bw = BoundaryWeightedCELoss(lam=float(getattr(args, 'cbw_lambda', 3.0)),
                                           radius=int(getattr(args, 'cbw_radius', 2)))
        # 门控加权（2026-11-25）：掩码取自 FGR 的门控高频响应（networks/fgr.py 的
        # last_gated_hf），形状 (B,1,H,W)，逐图按最大值归一后在 [0,1]，w = 1 + gamma·m
        rhd_gate = int(getattr(args, 'rhd_gate', 0))
        rhd_gamma = float(getattr(args, 'rhd_gate_gamma', 1.0))
        fgr0 = None
        if rhd_gate:
            def _find_fgr_mask_module(net):
                mods = getattr(net, 'fgr_modules', None)
                if mods is None:
                    mods = getattr(getattr(net, 'decoder', None), 'fgr_all', None)
                return mods
            mods = _find_fgr_mask_module(model)
            if not mods:
                raise RuntimeError('--rhd_gate 需要模型带 FGR（--fgr 1），当前网络没有 fgr 模块')
            for m in mods:
                m.export_hf = True
            # 取分辨率最高的一级（PlainUNet 的 fgr_modules 是深→浅排列：28² … 224²）。
            # 用最浅一级拿 224² 的门控高频图，掩码才有空间细节；低层 28² 上采样太粗。
            fgr0 = max(mods, key=lambda m: int(m.dct_base.shape[-1]))

        def _gate_map(out):
            if fgr0 is None:
                return None
            m = getattr(fgr0, 'last_gated_hf', None)
            if m is None:
                return None
            if m.shape[-2:] != out.shape[-2:]:
                m = torch.nn.functional.interpolate(m, size=out.shape[-2:],
                                                    mode='bilinear', align_corners=False)
            return m / (m.amax(dim=(2, 3), keepdim=True) + 1e-6)

        def seg_loss(out, label):
            """基础项 + rhd_w·区域 HD 项（两侧距离剖面按各自质量归一）。"""
            if rhd_base == 'bw_ce_dice':
                l_main, l_ce, l_dice = bw_ce_dice_parts(out, label, ce_bw, dice_loss)
            elif rhd_base == 'bce_dice_sum':
                l_main, l_ce, l_dice = bce_dice_sum_parts(out, label)
            else:
                l_ce = ce_loss(out, label[:].long())
                l_dice = dice_loss(out, label, softmax=True)
                l_main = 0.5 * l_ce + 0.5 * l_dice
            l_rhd = regional_hd_loss(out, label, term=rhd_term, iters=rhd_iters,
                                     alpha=rhd_alpha,
                                     gate_map=_gate_map(out),
                                     gate_gamma=(rhd_gamma if rhd_gate else 0.0),
                                     profile=getattr(args, 'rhd_profile', 'mean'),
                                     p=float(getattr(args, 'rhd_p', 4.0)),
                                     topk=int(getattr(args, 'rhd_topk', 64)),
                                     topk_tau=float(getattr(args, 'rhd_topk_tau', 0.5)),
                                     topk_scale=float(getattr(args, 'rhd_topk_scale', 16.0)),
                                     topk_shape=str(getattr(args, 'rhd_topk_shape', 'linear')),
                                     topk_cap=float(getattr(args, 'rhd_topk_cap', 32.0)),
                                     spacing_yx=float(getattr(args, 'rhd_spacing_yx', 1.0)))
            seg_loss.parts = (l_ce.detach(), l_dice.detach(), l_rhd.detach())
            return (l_main + rhd_state['w'] * l_rhd), l_ce
        seg_loss.parts = None
    elif loss_name == 'tailcvar':
        # 病例级尾部风险（Tail-CVaR，2026-12-05）。像素级距离聚合已封口，这里换的是
        # **聚合对象**：先把每个病例压成一个距离剖面标量，再对病例分布取 CVaR。
        #   per_i = RHD sym（逐样本，mean 剖面，I=tc_iters）
        #   L = BCE+Dice + w_mean·mean_i(per_i) + w_tail·CVaR_q({EMA_i})
        # 阈值来自 per-case loss 的 EMA 记忆库：bs=8 时直接用 batch 分位太噪。
        # 梯度只经由当前 batch 中位于尾部的病例回传；库内其它病例只参与定阈值。
        from utils import regional_hd_loss
        tc = tail_state
        tc.update({
            'w_mean': float(getattr(args, 'tc_w_mean', 0.5)),
            'w_tail': float(getattr(args, 'tc_w_tail', 1.0)),
            'q': float(getattr(args, 'tc_q', 0.2)),
            'ema': float(getattr(args, 'tc_ema', 0.9)),
            'warmup': int(getattr(args, 'tc_warmup', 10)),
            'iters': int(getattr(args, 'tc_iters', 6)),
            'profile': str(getattr(args, 'tc_profile', 'mean')),
            'alpha': float(getattr(args, 'tc_alpha', 2.0)),
            'topk': int(getattr(args, 'tc_topk', 64)),
        })

        def seg_loss(out, label):
            l_main, l_ce, l_dice = bce_dice_sum_parts(out, label)
            if tc['profile'] == 'softmax':
                # 逐病例软最大值：直接用 term='h' 的 alpha-LogSumExp，
                # 除以 I 归一，使量级与 mean 剖面可比。
                per = regional_hd_loss(out, label, term='h', iters=tc['iters'],
                                       alpha=tc['alpha'], profile='mean',
                                       return_per=True)
            elif tc['profile'] == 'topk':
                # 两侧各取最远 k 个像素，EDT 精确距离、不截断；k 固定，单点权重 1/k。
                per = regional_hd_loss(out, label, term='sym', iters=tc['iters'],
                                       profile='topk', topk=tc['topk'],
                                       topk_tau=0.5, topk_scale=16.0,
                                       topk_shape='linear', topk_cap=32.0,
                                       spacing_yx=0.665, return_per=True)
            else:
                per = regional_hd_loss(out, label, term='sym', iters=tc['iters'],
                                       profile='mean', return_per=True)
            b = per.shape[0]
            valid = (label.reshape(b, -1).sum(dim=1) > 0).float()
            cases = tc['cases']
            if cases is None or len(cases) != b:
                cases = [str(i) for i in range(b)]
            l_mean, l_tail, tc['bank'] = tail_cvar_case_loss(
                per, valid, cases, tc['bank'], q=tc['q'], ema=tc['ema'])
            s = 1.0 if tc['warmup'] <= 0 else min(1.0, epoch_num / float(tc['warmup']))
            seg_loss.parts = (l_ce.detach(), l_dice.detach(),
                              l_mean.detach(), l_tail.detach())
            return (l_main + tc['w_mean'] * l_mean
                    + s * tc['w_tail'] * l_tail), l_ce
        seg_loss.parts = None
    elif loss_name == 'rhdcvar':
        # 2026-11-29：按「距离轴」分工的 RHD × CVaR 融合。
        #   0 ~ I 像素  → RHD tail 剖面（p 次根聚合，两侧按误差区质量归一）
        #   > I 像素    → CVaR_d_offset（只保留超出窗口的错误，q 取小值）
        # 两项像素集合不相交：RHD 的 d+ 在 I 处截断（窗口外恒为 I、梯度为 0），
        # CVaR 项用 (D - I)_+ 把窗口内的错误整体压成 0，所以同一像素不会被两次计权。
        hyb_w_in = float(getattr(args, 'hyb_w_in', 0.65))
        hyb_w_far = float(getattr(args, 'hyb_w_far', 0.07))
        hyb_iters = int(getattr(args, 'hyb_iters', 16))
        hyb_p = float(getattr(args, 'hyb_p', 1.0))
        hyb_q = float(getattr(args, 'hyb_q', 0.02))

        def seg_loss(out, label):
            total, l_ce, l_dice, l_in, l_far = rhdcvar_seg_loss_parts(
                out, label, w_in=hyb_w_in, w_far=hyb_w_far,
                iters=hyb_iters, p=hyb_p, q=hyb_q)
            seg_loss.parts = (l_ce.detach(), l_dice.detach(),
                              l_in.detach(), l_far.detach())
            return total, l_ce
        seg_loss.parts = None
    elif loss_name == 'otbl':
        # 2026-12-02：软边界最优传输（OTBL）。A0 基础项 + otbl_w·Sinkhorn 边界匹配；
        # 代价有界，避免 RHD 无界尾部在弱骨干上把 Dice 拉崩。
        from utils import boundary_ot_loss
        otbl_w = float(getattr(args, 'otbl_w', 0.05))
        otbl_k = int(getattr(args, 'otbl_k', 256))
        otbl_tau = float(getattr(args, 'otbl_tau', 16.0))
        otbl_eps = float(getattr(args, 'otbl_eps', 0.1))
        otbl_iters = int(getattr(args, 'otbl_iters', 20))
        otbl_sy = float(getattr(args, 'otbl_spacing_yx', 1.0))

        def seg_loss(out, label):
            l_main, l_ce, l_dice = bce_dice_sum_parts(out, label)
            l_ot = boundary_ot_loss(out, label, k=otbl_k, tau=otbl_tau,
                                    eps=otbl_eps, iters=otbl_iters,
                                    spacing_yx=otbl_sy)
            seg_loss.parts = (l_ce.detach(), l_dice.detach(), l_ot.detach())
            return l_main + otbl_w * l_ot, l_ce
        seg_loss.parts = None
    elif loss_name == 'otblu':
        # 2026-12-03：unbalanced OTBL。边缘约束用 KL 松弛，允许丢弃多余预测边界质量，
        # 直接针对假阳岛与远端漏检；cost/采样与 otbl 完全一致，只改 Sinkhorn 边缘项。
        from utils import boundary_ot_loss
        otbl_w = float(getattr(args, 'otbl_w', 0.2))
        otbl_k = int(getattr(args, 'otbl_k', 256))
        otbl_tau = float(getattr(args, 'otbl_tau', 16.0))
        otbl_eps = float(getattr(args, 'otbl_eps', 0.1))
        otbl_iters = int(getattr(args, 'otbl_iters', 20))
        otbl_sy = float(getattr(args, 'otbl_spacing_yx', 1.0))
        otbl_mass_tau = float(getattr(args, 'otbl_mass_tau', 0.2))

        def seg_loss(out, label):
            l_main, l_ce, l_dice = bce_dice_sum_parts(out, label)
            l_ot = boundary_ot_loss(out, label, k=otbl_k, tau=otbl_tau,
                                    eps=otbl_eps, iters=otbl_iters,
                                    spacing_yx=otbl_sy, mass_tau=otbl_mass_tau)
            seg_loss.parts = (l_ce.detach(), l_dice.detach(), l_ot.detach())
            return l_main + otbl_w * l_ot, l_ce
        seg_loss.parts = None
    elif loss_name == 'otblv':
        # 2026-12-03：OTBL 变体（代价形状 / 单边指派），用于分离 OT 的尾部机制。
        from utils import boundary_ot_loss
        otbl_w = float(getattr(args, 'otbl_w', 0.2))
        otbl_k = int(getattr(args, 'otbl_k', 256))
        otbl_tau = float(getattr(args, 'otbl_tau', 16.0))
        otbl_eps = float(getattr(args, 'otbl_eps', 0.1))
        otbl_iters = int(getattr(args, 'otbl_iters', 20))
        otbl_sy = float(getattr(args, 'otbl_spacing_yx', 1.0))
        otbl_cost = str(getattr(args, 'otbl_cost', 'clamp'))
        otbl_term = str(getattr(args, 'otbl_term', 'sym'))

        def seg_loss(out, label):
            l_main, l_ce, l_dice = bce_dice_sum_parts(out, label)
            l_ot = boundary_ot_loss(out, label, k=otbl_k, tau=otbl_tau,
                                    eps=otbl_eps, iters=otbl_iters,
                                    spacing_yx=otbl_sy, cost_mode=otbl_cost,
                                    term=otbl_term)
            seg_loss.parts = (l_ce.detach(), l_dice.detach(), l_ot.detach())
            return l_main + otbl_w * l_ot, l_ce
        seg_loss.parts = None
    elif loss_name == 'otblsb':
        # 2026-12-03：半松弛 OT。GT 边缘硬约束（保证所有 GT 边界点被覆盖），
        # 预测侧用 KL 松弛（允许丢弃假阳岛质量）。修复 UOT 两侧都放松导致梯度消失的问题。
        from utils import boundary_ot_loss
        otbl_w = float(getattr(args, 'otbl_w', 0.2))
        otbl_k = int(getattr(args, 'otbl_k', 256))
        otbl_tau = float(getattr(args, 'otbl_tau', 16.0))
        otbl_eps = float(getattr(args, 'otbl_eps', 0.1))
        otbl_iters = int(getattr(args, 'otbl_iters', 20))
        otbl_sy = float(getattr(args, 'otbl_spacing_yx', 1.0))
        otbl_mass_tau = float(getattr(args, 'otbl_mass_tau', 0.2))

        def seg_loss(out, label):
            l_main, l_ce, l_dice = bce_dice_sum_parts(out, label)
            l_ot = boundary_ot_loss(out, label, k=otbl_k, tau=otbl_tau,
                                    eps=otbl_eps, iters=otbl_iters,
                                    spacing_yx=otbl_sy, mass_tau=otbl_mass_tau,
                                    hard_gt=True)
            seg_loss.parts = (l_ce.detach(), l_dice.detach(), l_ot.detach())
            return l_main + otbl_w * l_ot, l_ce
        seg_loss.parts = None
    elif loss_name == 'bures':
        # 2026-12-03：Bures-Wasserstein（高斯 OT），闭式匹配边界点集均值+协方差。
        from utils import boundary_bures_loss
        bw_w = float(getattr(args, 'bures_w', 3.0))
        bw_k = int(getattr(args, 'otbl_k', 256))
        bw_sy = float(getattr(args, 'otbl_spacing_yx', 1.0))
        bw_mode = str(getattr(args, 'bures_mode', 'both'))

        def seg_loss(out, label):
            l_main, l_ce, l_dice = bce_dice_sum_parts(out, label)
            l_bw = boundary_bures_loss(out, label, k=bw_k, spacing_yx=bw_sy,
                                       mode=bw_mode)
            seg_loss.parts = (l_ce.detach(), l_dice.detach(), l_bw.detach())
            return l_main + bw_w * l_bw, l_ce
        seg_loss.parts = None
    elif loss_name == 'chamfer':
        # 2026-12-04：Chamfer 距离（非 OT 的点集最近邻匹配），双向平均/取最大。
        from utils import boundary_chamfer_loss
        cd_w = float(getattr(args, 'chamfer_w', 3.0))
        cd_k = int(getattr(args, 'otbl_k', 256))
        cd_sy = float(getattr(args, 'otbl_spacing_yx', 1.0))
        cd_mode = str(getattr(args, 'chamfer_mode', 'sum'))
        cd_tau = float(getattr(args, 'chamfer_tau', 0.0))

        def seg_loss(out, label):
            l_main, l_ce, l_dice = bce_dice_sum_parts(out, label)
            l_cd = boundary_chamfer_loss(out, label, k=cd_k, spacing_yx=cd_sy,
                                         mode=cd_mode, tau=cd_tau)
            seg_loss.parts = (l_ce.detach(), l_dice.detach(), l_cd.detach())
            return l_main + cd_w * l_cd, l_ce
        seg_loss.parts = None
    elif loss_name == 'cpd':
        # 2026-12-04：Coherent Point Drift（GMM 软最近邻配准，非 OT）。
        from utils import boundary_cpd_loss
        cpd_w = float(getattr(args, 'cpd_w', 0.2))
        cpd_k = int(getattr(args, 'otbl_k', 256))
        cpd_sy = float(getattr(args, 'otbl_spacing_yx', 1.0))
        cpd_sigma = float(getattr(args, 'cpd_sigma', 0.05))
        cpd_out = float(getattr(args, 'cpd_outlier', 0.1))
        cpd_mode = str(getattr(args, 'cpd_mode', 'sym'))

        def seg_loss(out, label):
            l_main, l_ce, l_dice = bce_dice_sum_parts(out, label)
            l_cpd = boundary_cpd_loss(out, label, k=cpd_k, spacing_yx=cpd_sy,
                                      sigma=cpd_sigma, outlier=cpd_out,
                                      mode=cpd_mode)
            seg_loss.parts = (l_ce.detach(), l_dice.detach(), l_cpd.detach())
            return l_main + cpd_w * l_cpd, l_ce
        seg_loss.parts = None
    elif loss_name == 'mw1':
        # 2026-12-03：Max-sliced Wasserstein，取最差投影方向的 1D OT，直接对 HD 最坏方向。
        from utils import boundary_maxsliced_loss
        mw_w = float(getattr(args, 'mw_w', 0.5))
        mw_k = int(getattr(args, 'otbl_k', 256))
        mw_sy = float(getattr(args, 'otbl_spacing_yx', 1.0))

        def seg_loss(out, label):
            l_main, l_ce, l_dice = bce_dice_sum_parts(out, label)
            l_mw = boundary_maxsliced_loss(out, label, k=mw_k, spacing_yx=mw_sy)
            seg_loss.parts = (l_ce.detach(), l_dice.detach(), l_mw.detach())
            return l_main + mw_w * l_mw, l_ce
        seg_loss.parts = None
    elif loss_name == 'mmd':
        # 2026-12-03：边界点集 MMD，非 OT 的分布对比路线。
        from utils import boundary_mmd_loss
        mmd_w = float(getattr(args, 'mmd_w', 0.2))
        mmd_k = int(getattr(args, 'otbl_k', 256))
        mmd_sigma = float(getattr(args, 'mmd_sigma', 0.1))
        mmd_sy = float(getattr(args, 'otbl_spacing_yx', 1.0))

        def seg_loss(out, label):
            l_main, l_ce, l_dice = bce_dice_sum_parts(out, label)
            l_mmd = boundary_mmd_loss(out, label, k=mmd_k, sigma=mmd_sigma,
                                      spacing_yx=mmd_sy)
            seg_loss.parts = (l_ce.detach(), l_dice.detach(), l_mmd.detach())
            return l_main + mmd_w * l_mmd, l_ce
        seg_loss.parts = None
    elif loss_name == 'actcont':
        # 2026-12-03：active contour 周长/面积项，直接约束边界几何。
        from utils import active_contour_loss
        ac_w = float(getattr(args, 'ac_w', 1.0))
        ac_sy = float(getattr(args, 'otbl_spacing_yx', 1.0))

        def seg_loss(out, label):
            l_main, l_ce, l_dice = bce_dice_sum_parts(out, label)
            l_ac = active_contour_loss(out, label, spacing_yx=ac_sy)
            seg_loss.parts = (l_ce.detach(), l_dice.detach(), l_ac.detach())
            return l_main + ac_w * l_ac, l_ce
        seg_loss.parts = None
    elif loss_name == 'otblhd':
        # 2026-12-02：OTBL + 有界 top-k 边界 HD。OT 负责均值/ASSD，HD 项负责尾部。
        from utils import boundary_ot_loss, boundary_topk_hd_loss
        otbl_w = float(getattr(args, 'otbl_w', 0.5))
        otbl_k = int(getattr(args, 'otbl_k', 256))
        otbl_tau = float(getattr(args, 'otbl_tau', 16.0))
        otbl_eps = float(getattr(args, 'otbl_eps', 0.1))
        otbl_iters = int(getattr(args, 'otbl_iters', 20))
        otbl_sy = float(getattr(args, 'otbl_spacing_yx', 1.0))
        hd_w = float(getattr(args, 'otbl_hd_w', 0.2))
        hd_k = int(getattr(args, 'otbl_hd_k', 16))
        hd_tau = float(getattr(args, 'otbl_hd_tau', 16.0))

        def seg_loss(out, label):
            l_main, l_ce, l_dice = bce_dice_sum_parts(out, label)
            l_ot = boundary_ot_loss(out, label, k=otbl_k, tau=otbl_tau,
                                    eps=otbl_eps, iters=otbl_iters,
                                    spacing_yx=otbl_sy)
            l_hd = boundary_topk_hd_loss(out, label, k=otbl_k, hd_k=hd_k,
                                         tau=hd_tau, spacing_yx=otbl_sy)
            seg_loss.parts = (l_ce.detach(), l_dice.detach(),
                              l_ot.detach(), l_hd.detach())
            return l_main + otbl_w * l_ot + hd_w * l_hd, l_ce
        seg_loss.parts = None
    elif loss_name == 'cahl':
        # 2026-12-02：连通域/孤立岛惩罚，针对 HD 的 max 尾部。
        from utils import connectivity_aware_loss
        cahl_w = float(getattr(args, 'cahl_w', 0.1))
        cahl_tau = float(getattr(args, 'cahl_tau', 8.0))
        cahl_sy = float(getattr(args, 'otbl_spacing_yx', 1.0))

        def seg_loss(out, label):
            l_main, l_ce, l_dice = bce_dice_sum_parts(out, label)
            l_c = connectivity_aware_loss(out, label, tau=cahl_tau,
                                          spacing_yx=cahl_sy)
            seg_loss.parts = (l_ce.detach(), l_dice.detach(), l_c.detach())
            return l_main + cahl_w * l_c, l_ce
        seg_loss.parts = None
    elif loss_name == 'surfdice':
        # 2026-12-02：容差带表面 Dice，直接对齐边界带命中。
        from utils import surface_dice_loss
        sd_w = float(getattr(args, 'surfdice_w', 0.5))
        sd_tau = float(getattr(args, 'surfdice_tau', 4.0))
        sd_sy = float(getattr(args, 'otbl_spacing_yx', 1.0))

        def seg_loss(out, label):
            l_main, l_ce, l_dice = bce_dice_sum_parts(out, label)
            l_sd = surface_dice_loss(out, label, tau=sd_tau, spacing_yx=sd_sy)
            seg_loss.parts = (l_ce.detach(), l_dice.detach(), l_sd.detach())
            return l_main + sd_w * l_sd, l_ce
        seg_loss.parts = None
    elif loss_name == 'mom':
        # 2026-11-27：全局形状矩匹配（面积/质心/二阶矩），作用面与 DDBE 不重叠
        from utils import moment_shape_loss
        mom_w = float(getattr(args, 'mom_w', 1.0))

        def seg_loss(out, label):
            l_main, l_ce, l_dice = bce_dice_sum_parts(out, label)
            l_mom = moment_shape_loss(out, label)
            seg_loss.parts = (l_ce.detach(), l_dice.detach(), l_mom.detach())
            return l_main + mom_w * l_mom, l_ce
        seg_loss.parts = None
    elif loss_name == 'bdice':
        # 2026-11-27：容差带边界 Dice（boundary-IoU 软版），只罚轮廓带内、不碰远处
        from utils import band_dice_loss
        bd_w = float(getattr(args, 'bdice_w', 0.5))
        bd_tau = int(getattr(args, 'bdice_tau', 2))

        def seg_loss(out, label):
            l_main, l_ce, l_dice = bce_dice_sum_parts(out, label)
            l_bd = band_dice_loss(out, label, tau=bd_tau)
            seg_loss.parts = (l_ce.detach(), l_dice.detach(), l_bd.detach())
            return l_main + bd_w * l_bd, l_ce
        seg_loss.parts = None
    elif loss_name == 'bdou':
        # 2026-12-09：B-DoU（Sun et al., MICCAI 2023）叠在 A0 基础项上，单变量对照。
        # 原文是单独用 B-DoU 训练；这里沿用本项目"加项"口径（A0 + w·B-DoU），
        # 保证与同格 A0/split 基线只差一个 B-DoU 项。
        from utils import boundary_dou_loss
        bdou_w = float(getattr(args, 'bdou_w', 0.5))
        bdou_floor = float(getattr(args, 'bdou_alpha_floor', 0.0))
        bdou_amax = float(getattr(args, 'bdou_alpha_max', 0.8))

        def seg_loss(out, label):
            l_main, l_ce, l_dice = bce_dice_sum_parts(out, label)
            l_bd = boundary_dou_loss(out, label, alpha_floor=bdou_floor, alpha_max=bdou_amax)
            seg_loss.parts = (l_ce.detach(), l_dice.detach(), l_bd.detach())
            return l_main + bdou_w * l_bd, l_ce
        seg_loss.parts = None
    elif loss_name == 'skelrecall':
        # 2026-12-09：Skeleton Recall（Kirchhoff et al., ECCV 2024）叠在 A0 基础项上。
        # 骨架由 GT 在 CPU 上算（skimage），不参与梯度；与同格 split 基线只差这一个附加项。
        from utils import soft_skeleton_recall_loss
        sr_w = float(getattr(args, 'skelrecall_w', 0.5))
        sr_tube = int(getattr(args, 'skelrecall_tube', 2))

        def seg_loss(out, label):
            l_main, l_ce, l_dice = bce_dice_sum_parts(out, label)
            l_sr = soft_skeleton_recall_loss(out, label, tube_radius=sr_tube)
            seg_loss.parts = (l_ce.detach(), l_dice.detach(), l_sr.detach())
            return l_main + sr_w * l_sr, l_ce
        seg_loss.parts = None
    elif loss_name == 'bw_ce_dice':
        # 2026-12-01：A0 基础项 + GT 边界带加权 CE（只动 CE 的逐像素权重，单变量）。
        from utils import BoundaryWeightedCELoss
        ce_bw = BoundaryWeightedCELoss(lam=float(getattr(args, 'cbw_lambda', 3.0)),
                                       radius=int(getattr(args, 'cbw_radius', 2)))

        def seg_loss(out, label):
            """边界带加权 CE + soft Dice，两项各 1.0（与 A0 的 BCE+Dice 同量纲）。"""
            total, l_ce, l_dice = bw_ce_dice_parts(out, label, ce_bw, dice_loss)
            seg_loss.parts = (l_ce.detach(), l_dice.detach())
            return total, l_ce
        seg_loss.parts = None
    elif loss_name == 'bndsoft':
        from utils import boundary_soft_ce
        bnd_eps = float(getattr(args, 'bnd_eps', 0.25))
        bnd_radius = int(getattr(args, 'bnd_radius', 1))

        def seg_loss(out, label):
            """损失改进 C：边界带软标签 CE + 硬 Dice（单变量降低歧义带监督强度）。"""
            l_ce = boundary_soft_ce(out, label, eps=bnd_eps, radius=bnd_radius)
            return 0.5 * l_ce + 0.5 * dice_loss(out, label, softmax=True), l_ce
    elif loss_name in ('weave5', 'weave4'):
        # weave4 = 同一套五项里的 L_uncert 权重置 0，用来单变量判断不确定项本身值不值
        aux_loss = WeaveSegFiveTermLoss(
            lam_uncert=(1.0 if loss_name == 'weave5' else 0.0)).cuda()

        def seg_loss(out, label):
            """WeaveSeg Eq.(12)：L_mask + 0.5L_fg + 0.5L_bg + 0.3L_tri [+ L_uncert]。"""
            return aux_loss(out, label)
    elif loss_name == 'bce_iou_dice':
        def seg_loss(out, label):
            """FDFUNet 论文 Eq.(6)：0.5·BCE + 0.5·IoU + Dice（前景概率上的 soft 形式）。"""
            prob = torch.softmax(out, dim=1)[:, 1]
            tgt = label.float()
            if tgt.dim() == 4:
                tgt = tgt[:, 0]
            bce = F.binary_cross_entropy(prob.clamp(1e-6, 1 - 1e-6), tgt)
            inter = (prob * tgt).sum()
            union = prob.sum() + tgt.sum() - inter
            iou = 1.0 - (inter + 1.0) / (union + 1.0)
            dice = 1.0 - (2.0 * inter + 1.0) / (prob.sum() + tgt.sum() + 1.0)
            return 0.5 * bce + 0.5 * iou + dice, bce
    elif loss_name == 'bce_dice':
        # 2026-11-20 对齐口径：BCEWithLogits + soft Dice 等权（同组研究生 UNet 复现配置）。
        # 二分类下 logit 差 (out[:,1]-out[:,0]) 的 BCE 与 CE(softmax) 数学等价，因此这里
        # 与 ce_dice /默认分支）数值上只差浮点误差；分开写是为了让命令行口径逐字对上。
        def seg_loss(out, label):
            logit = out[:, 1] - out[:, 0]
            tgt = label.float()
            if tgt.dim() == 4:
                tgt = tgt[:, 0]
            l_bce = F.binary_cross_entropy_with_logits(logit, tgt)
            prob = torch.sigmoid(logit)
            inter = (prob * tgt).sum()
            l_dice = 1.0 - (2.0 * inter + 1.0) / (prob.sum() + tgt.sum() + 1.0)
            return 0.5 * l_bce + 0.5 * l_dice, l_bce
    elif loss_name == 'bce_dice_sum':
        # A0 口径（2026-11-21）：BCEWithLogits + soft Dice 各权重 1.0 相加，逐样本 Dice 求均值
        def seg_loss(out, label):
            total, l_bce, _ = bce_dice_sum_parts(out, label)
            return total, l_bce
        seg_loss.parts = None
    elif loss_name == 'ce_dice46':
        def seg_loss(out, label):
            """论文 Eq.(14) 口径：0.4·CE + 0.6·Dice（无类别权重）。"""
            l_ce = ce_loss(out, label[:].long())
            return 0.4 * l_ce + 0.6 * dice_loss(out, label, softmax=True), l_ce
    elif loss_name == 'ce_dice_unc':
        aux_loss = UncertaintyWeightedCEDice(ce_loss, dice_loss).cuda()

        def seg_loss(out, label):
            """Kendall 同方差不确定性加权 CE+Dice（初始等价 0.5/0.5）。"""
            return aux_loss(out, label)
    elif loss_name == 'dna':
        # DNA-TLoss（Front Med 2026，正式发表）：Student's t NLL + 逐样本 ν + 逐像素 λ + 多尺度。
        # ν/λ 都是可学习量，模块挂到 aux_loss 上以进入优化器；原图经 dna_state 注入。
        from utils import DNATLoss
        dna_loss = DNATLoss(size=int(getattr(args, 'img_size', 224))).cuda()
        aux_loss = dna_loss
        dna_state = {'img': None}

        def seg_loss(out, label):
            l, l_abs = dna_loss(out, label, dna_state['img'])
            seg_loss.parts = (l_abs.detach(),)
            return l, l_abs
        seg_loss.parts = None
    elif loss_name == 'singr':
        # SiNGR（MICCAI 2024，正式发表）：GT 换成有符号归一化测地变换图，
        # 对 tanh(logit) 做 signed focal 回归；官方超参 α=2、β=1、margin=0.5。
        # 需要原图算测地图，与 sw 一样用可变容器从训练循环注入（seg_loss 签名共用）。
        from utils import singr_loss_parts
        singr_state = {'img': None}
        sg_alpha = float(getattr(args, 'singr_alpha', 2.0))
        sg_beta = float(getattr(args, 'singr_beta', 1.0))
        sg_margin = float(getattr(args, 'singr_margin', 0.5))
        sg_lamb = float(getattr(args, 'singr_lamb', 0.5))

        def seg_loss(out, label):
            l, l_abs = singr_loss_parts(out, label, singr_state['img'],
                                        alpha=sg_alpha, beta=sg_beta,
                                        margin=sg_margin, lamb=sg_lamb)
            seg_loss.parts = (l.detach(), l_abs.detach())
            return l, l_abs
        seg_loss.parts = None
    elif loss_name == 'hdnext':
        # HDNeXt（ACCV 2024）L_CR = 曲率项（TSC）+ RSF 区域拟合项，叠在 A0 基础项上。
        # 原图经 hd_state 注入（同 singr/dna）；--hd_warmup 之前 w=0，对应原文
        # "先让网络产生稳定预测，再引入 L_CR"（原文未给具体 epoch 数，这里取 5）。
        from utils import hdnext_lcr_parts
        hd_state = {'img': None, 'w': 0.0,
                    'warmup': int(getattr(args, 'hd_warmup', 5))}
        hd_w = float(getattr(args, 'hd_w', 1.0))
        hd_curve_w = float(getattr(args, 'hd_curve_w', 0.02))
        hd_data_w = float(getattr(args, 'hd_data_w', 1.0))
        hd_sigma = float(getattr(args, 'hd_sigma', 3.0))

        def seg_loss(out, label):
            l_main, l_ce, l_dice = bce_dice_sum_parts(out, label)
            l_curve, l_data = hdnext_lcr_parts(out, hd_state['img'], sigma=hd_sigma)
            l_cr = hd_curve_w * l_curve + hd_data_w * l_data
            seg_loss.parts = (l_ce.detach(), l_dice.detach(), l_cr.detach())
            return l_main + hd_state['w'] * l_cr, l_ce
        seg_loss.parts = None
    elif loss_name == 'marzola':
        # Marzola et al., IEEE IUS 2023：GDL + 公共支撑 Dice(CDL) + 公共支撑边界项(BL)。
        # 原文为本任务的同域方法（颈动脉 IMC 超声），两项公共支撑都按「GT 与预测在该列
        # 都有前景」定义。mz_mode=cdl 只跑论文报告最优的 CDL；temporal 复现其动态权重。
        from utils import marzola_loss_parts
        mz_mode = str(getattr(args, 'mz_mode', 'cdl'))
        mz_state = {
            'mode': mz_mode,
            'stage': 1,
            's1': float(getattr(args, 'mz_stage1', 0.25)),
            's2': float(getattr(args, 'mz_stage2', 0.50)),
            'w': (0.0, 1.0, 0.0) if mz_mode == 'cdl' else (1.0, 0.0, 0.0),
            'sum': [0.0, 0.0, 0.0],
            'n': 0,
        }

        def seg_loss(out, label):
            total, l_gdl, l_cdl, l_bl = marzola_loss_parts(out, label,
                                                          weights=mz_state['w'])
            if mz_state['mode'] == 'temporal':
                mz_state['sum'][0] += float(l_gdl.detach())
                mz_state['sum'][1] += float(l_cdl.detach())
                mz_state['sum'][2] += float(l_bl.detach())
                mz_state['n'] += 1
            seg_loss.parts = (l_gdl.detach(), l_cdl.detach(), l_bl.detach())
            return total, l_gdl.detach()
        seg_loss.parts = None
    elif loss_name == 'sw':
        from utils import SampleWeightedCEDice
        sw_loss = SampleWeightedCEDice(num_classes)
        # 权重按 batch 传入：seg_loss 的签名被十几个分支共用，用可变容器避免全量改签名
        sw_state = {'w': None}

        def seg_loss(out, label):
            """样本级加权 0.5CE+0.5Dice；w 全 1 时与 §0 基线数值一致。"""
            return sw_loss(out, label, sw_state['w'])
    else:
        def seg_loss(out, label):
            l_ce = ce_loss(out, label[:].long())
            return 0.5 * l_ce + 0.5 * dice_loss(out, label, softmax=True), l_ce
    # 优化器口径：sgd = 项目历次实验（momentum 0.9 + poly 0.9 衰减）；
    # adamw = BDFR-Net 论文口径（AdamW，lr/wd 由命令行给，恒定 lr，论文未给调度）
    optim_name = getattr(args, 'optim', 'sgd')
    if optim_name == 'adamw':
        params = trainable_params + (list(aux_loss.parameters()) if aux_loss is not None else [])
        # wd 由 --wd 给（对齐口径要求 0；历史 BDFR 臂是 1e-4）
        optimizer = optim.AdamW(params, lr=base_lr, weight_decay=float(getattr(args, 'wd', 0.0)))
    elif optim_name == 'adam':
        # FDFUNet 论文口径：Adam，lr 由命令行给（1e-4），无 weight decay
        adam_params = trainable_params + (list(aux_loss.parameters()) if aux_loss is not None else [])
        optimizer = optim.Adam(adam_params, lr=base_lr, weight_decay=0)
    elif aux_loss is not None:
        # 损失侧的可学习参数（log σ² 或 Su 的 1×1 头）也要进优化器
        optimizer = optim.SGD(trainable_params + list(aux_loss.parameters()),
                              lr=base_lr, momentum=0.9, weight_decay=0.0001)
    else:
        optimizer = optim.SGD(trainable_params, lr=base_lr, momentum=0.9, weight_decay=0.0001)
    # 张量板走统一入口：目录过长/无权限/磁盘满都不会打断训练（最差退化为不记录）
    writer = open_summary_writer(os.path.join(snapshot_path, 'log'))
    iter_num = 0
    max_epoch = args.max_epochs
    grad_accum = max(1, getattr(args, 'grad_accum', 1))
    steps_per_epoch = (len(trainloader) + grad_accum - 1) // grad_accum
    max_iterations = args.max_epochs * steps_per_epoch  # max_epoch = max_iterations // len(trainloader) + 1
    logging.info("{} iterations per epoch. {} max iterations ".format(len(trainloader), max_iterations))
    # 斑点扰动一致性（--cons_w > 0）：第二视角 = 乘性斑点 + 每样本增益扰动。
    # 两视各自照旧算 0.5CE+0.5Dice，另加 1−Dice(p, p') 把跨扰动方差压下去。
    # --cons_off 1 是控制臂：第二视角不扰动（一致性恒 0），只测双前向/BN 统计的效应。
    cons_state = {
        'on': float(getattr(args, 'cons_w', 0.0)) > 0,
        'w': float(getattr(args, 'cons_w', 0.0)),
        'sigma': float(getattr(args, 'cons_sigma', 0.08)),
        'gain': float(getattr(args, 'cons_gain', 0.1)),
        'warmup': max(1, int(getattr(args, 'cons_warmup', 20))),
        'off': bool(getattr(args, 'cons_off', 0)),
        'l_cons': None,
    }
    # ABL（--abl 1）：方向头只在训练时算，权重前 --abl_warmup 轮线性升到 --abl_w
    abl_state = {
        'on': int(getattr(args, 'abl', 0)) > 0,
        'w': float(getattr(args, 'abl_w', 0.2)),
        'warmup': max(0, int(getattr(args, 'abl_warmup', 10))),
        'thr': float(getattr(args, 'abl_thr', 0.1)),
        'l_abl': None,
        'pixels': 0,
        'grad_checked': False,
    }
    best_performance = 0.0
    # NaN/Inf 守卫的容忍步数（连续非有限超过该值即中止），默认 20 步
    nan_patience = max(1, int(getattr(args, 'nan_patience', 20)))
    nan_streak = 0
    iterator = tqdm(range(max_epoch), ncols=70)
    for epoch_num in iterator:
        # Boundary 动态权重（2026-11-27）：每 epoch 更新一次，闭包里的 seg_loss 直接读到
        if loss_name == 'boundary' and bl_state['sched'] != 'const':
            bl_state['w'] = boundary_weight_at(epoch_num, max_epoch, bl_state['sched'],
                                               bl_state['w0'], bl_state['w1'],
                                               bl_state['start'], bl_state['frac'])
            logging.info('epoch %d boundary weight w_B=%.4f' % (epoch_num + 1, bl_state['w']))
        # RHD 动态权重（2026-11-30）：同一条曲线，早期误差本身就大、"最远 k 个"没有意义，
        # 末段区域已基本正确时尾部项才有信息量，故支持起始小、末段大。
        if loss_name == 'rhd' and rhd_state['sched'] != 'const':
            rhd_state['w'] = boundary_weight_at(epoch_num, max_epoch, rhd_state['sched'],
                                                rhd_state['w0'], rhd_state['w1'],
                                                rhd_state['start'], rhd_state['frac'])
            logging.info('epoch %d rhd weight w_R=%.5f' % (epoch_num + 1, rhd_state['w']))
        # HDNeXt：预热结束后再引入 L_CR（原文就是两阶段，先稳定预测再加损失）
        if loss_name == 'hdnext':
            hd_state['w'] = 0.0 if epoch_num < hd_state['warmup'] else hd_w
        # Marzola 动态权重：原文在 epoch 开始时按上一轮的损失值把权重调到
        # 「各项占总额的份额 = P_i」（w_i = P_i·Tot/L_i）。这里用上一 epoch 的
        # 平均损失算，整轮固定；stage 按训练进度 fraction 切（原文 20ep 的第 6/11 轮
        # 对应 25%/50%，本仓库 100ep 换算成同样的进度点）。
        if loss_name == 'marzola' and mz_state['mode'] == 'temporal':
            frac = float(epoch_num + 1) / max(1, max_epoch)
            mz_state['stage'] = (1 if frac <= mz_state['s1']
                                 else (2 if frac <= mz_state['s2'] else 3))
            if mz_state['stage'] == 1:
                mz_state['w'] = (1.0, 0.0, 0.0)
            elif mz_state['n'] > 0:
                means = [s / mz_state['n'] for s in mz_state['sum']]
                p = (0.25, 0.75, 0.0) if mz_state['stage'] == 2 else (0.1, 0.2, 0.7)
                active = [i for i, pi in enumerate(p) if pi > 0.0]
                tot = sum(means[i] for i in active) + 1e-8
                mz_state['w'] = tuple(
                    min(pi * tot / (means[i] + 1e-8), 1e3) if pi > 0.0 else 0.0
                    for i, pi in enumerate(p))
                logging.info('epoch %d marzola stage %d weights: gdl %.3f cdl %.3f bl %.3f'
                             '（上轮均值 %.4f/%.4f/%.4f）'
                             % (epoch_num + 1, mz_state['stage'],
                                mz_state['w'][0], mz_state['w'][1], mz_state['w'][2],
                                means[0], means[1], means[2]))
            mz_state['sum'] = [0.0, 0.0, 0.0]
            mz_state['n'] = 0
        optimizer.zero_grad()
        for i_batch, sampled_batch in enumerate(trainloader):
            image_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            image_batch, label_batch = image_batch.cuda(), label_batch.cuda()
            if int(getattr(args, 'freqmix', 0)) > 0 and str(getattr(args, 'freqmix_mode', 'cons')) == 'aug':
                from utils_freqmix import freq_mix_batch
                image_batch = freq_mix_batch(
                    image_batch,
                    float(getattr(args, 'freqmix_ratio', 0.1)),
                    float(getattr(args, 'freqmix_lam', 0.5)),
                )
            if loss_name == 'sw':
                sw_state['w'] = sampled_batch['weight'].cuda()
            if loss_name == 'singr':
                singr_state['img'] = image_batch
            if loss_name == 'dna':
                dna_state['img'] = image_batch
            if loss_name == 'hdnext':
                hd_state['img'] = image_batch
            if loss_name == 'tailcvar':
                tail_state['cases'] = sampled_batch['case']
            outputs = model(image_batch)
            aux = None
            maps = None
            sdf_map = None
            l_main_bl = None
            l_sdf = None
            l_ds = None
            l_abl = None
            abl_dir = None
            if isinstance(outputs, dict):
                # FDS：主输出 + 三级辅助 logits（各自上采样到 GT 分辨率后再算损失）
                # weaveseg：额外带 sf/sb/su 三个上下文 logits，供 Eq.(12) 的后三项
                aux = outputs.get('aux')
                maps = {k: outputs[k] for k in ('sf', 'sb', 'su') if k in outputs} or None
                sdf_map = outputs.get('sdf')
                abl_dir = outputs.get('abl')
                outputs = outputs['out']
            logits_main = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
            if isinstance(outputs, (tuple, list)):
                # XNet 双输出（低频/高频支）：每支各算一次分割损失，再对支数取平均
                loss = 0.0
                loss_ce = 0.0
                for out in outputs:
                    l, c = seg_loss(out, label_batch)
                    loss = loss + l
                    loss_ce = loss_ce + c
                loss = loss / len(outputs)
                loss_ce = loss_ce / len(outputs)
            elif maps is not None and aux_loss is not None:
                # weaveseg：Eq.(12) 的后三项作用在网络返回的 sf/sb/su 头上
                loss, loss_ce = aux_loss(outputs, label_batch, maps)
            else:
                loss, loss_ce = seg_loss(outputs, label_batch)
            # 2026-12-03：可叠加的边界/几何正则项，权重默认 0，不改主损失结构。
            biou_w = float(getattr(args, 'biou_w', 0.0))
            curv_w = float(getattr(args, 'curv_w', 0.0))
            norm_w = float(getattr(args, 'norm_w', 0.0))
            sp_w = float(getattr(args, 'sp_w', 0.0))
            sc_w = float(getattr(args, 'sc_w', 0.0))
            if (biou_w or curv_w or norm_w or sp_w or sc_w) and torch.is_tensor(logits_main):
                from utils import (boundary_iou_loss, curvature_loss,
                                   normal_consistency_loss, star_polar_loss,
                                   star_convex_projection_loss)
                l_geo = torch.zeros((), device=logits_main.device)
                if biou_w:
                    l_geo = l_geo + biou_w * boundary_iou_loss(
                        logits_main, label_batch,
                        band=int(getattr(args, 'biou_band', 3)))
                if curv_w:
                    l_geo = l_geo + curv_w * curvature_loss(logits_main, label_batch)
                if norm_w:
                    l_geo = l_geo + norm_w * normal_consistency_loss(
                        logits_main, label_batch)
                if sp_w:
                    l_geo = l_geo + sp_w * star_polar_loss(logits_main, label_batch)
                if sc_w:
                    l_geo = l_geo + sc_w * star_convex_projection_loss(
                        logits_main, label_batch)
                loss = loss + l_geo
            # cbDice（Centerline Boundary Dice, MICCAI 2024）：中心线边界 Dice，
            # 已归一化到 [0,1]，与 A0 主损失同量纲相加；默认关闭。
            cb_w = float(getattr(args, 'cbdice_w', 0.0))
            if cb_w > 0.0 and torch.is_tensor(logits_main):
                from utils_cbdice import soft_cbdice_loss
                l_cb = soft_cbdice_loss(
                    logits_main, label_batch,
                    iters=int(getattr(args, 'cbdice_iters', 10)))
                loss = loss + cb_w * l_cb
            # 2026-11-28：三项「文献族」附加损失（Poly-1 / 软周长 / 边缘梯度对齐）。
            # 全部挂在主损失之外，默认权重 0；只读 logits/label/image，不改主损失结构。
            l_add = None
            poly_eps = float(getattr(args, 'poly_eps', 0.0))
            perim_w = float(getattr(args, 'perim_w', 0.0))
            eg_w = float(getattr(args, 'edge_grad_w', 0.0))
            if (poly_eps > 0 or perim_w > 0 or eg_w > 0) and torch.is_tensor(logits_main):
                from utils import (poly1_term, perimeter_match_loss,
                                   edge_gradient_align_loss)
                l_add = torch.zeros((), device=logits_main.device)
                if poly_eps > 0:
                    l_add = l_add + poly_eps * poly1_term(logits_main, label_batch)
                if perim_w > 0:
                    l_add = l_add + perim_w * perimeter_match_loss(logits_main, label_batch)
                if eg_w > 0:
                    l_add = l_add + eg_w * edge_gradient_align_loss(
                        logits_main, image_batch,
                        smooth=int(getattr(args, 'edge_grad_smooth', 1)))
                loss = loss + l_add
            if main_bl is not None:
                # 主头距离项：Kervadec 边界损失（GT 有符号距离图加权）
                l_main_bl = main_bl(outputs, label_batch)
                loss = loss + main_bl_w * l_main_bl
            if aux:
                hw = label_batch.shape[-2:]
                l_ds = torch.zeros((), device=label_batch.device)
                for aux_logits, w_aux in aux:
                    if aux_logits.shape[-2:] != hw:
                        aux_logits = F.interpolate(aux_logits, size=hw, mode='bilinear',
                                                   align_corners=False)
                    l_aux, _ = seg_loss(aux_logits, label_batch)
                    loss = loss + w_aux * l_aux
                    l_ds = l_ds + w_aux * l_aux
            if sdf_map is not None:
                # 连续界面表示：只在 |d| < tau 的窄带内监督距离场（tanh 饱和之外无梯度），
                # 外加 eikonal 项让场保持"梯度模长为 1"的距离场性质。
                # 目标逐样本由 GT 距离变换生成，与数据集统计无关。
                tau = float(getattr(args, 'sdf_tau', 12.0))
                sdf_t = _sdf_target(label_batch, tau).unsqueeze(1).cuda()
                if sdf_map.shape[-2:] != sdf_t.shape[-2:]:
                    sdf_map = F.interpolate(sdf_map, size=sdf_t.shape[-2:],
                                            mode='bilinear', align_corners=False)
                band = (sdf_t.abs() < tau).float()
                cnt = band.sum().clamp(min=1.0)
                l_sdf = ((sdf_map - sdf_t).abs() * band).sum() / cnt / tau
                gy, gx = torch.gradient(sdf_map, dim=(2, 3))
                eik = (((gy ** 2 + gx ** 2).sqrt() - 1.0) ** 2 * band).sum() / cnt
                loss = loss + float(getattr(args, 'sdf_w', 1.0)) * (l_sdf + 0.02 * eik)
            if abl_state['on']:
                if abl_dir is None:
                    raise RuntimeError('--abl 1 但模型没有返回方向头输出（abl_head 未挂上）')
                s_abl = 1.0 if abl_state['warmup'] <= 0 else \
                    min(1.0, epoch_num / float(abl_state['warmup']))
                if s_abl > 0:
                    l_abl, n_pix, n_smp = active_boundary_loss(
                        logits_main, abl_dir, label_batch, thr=abl_state['thr'])
                    loss = loss + s_abl * abl_state['w'] * l_abl
                    abl_state['l_abl'] = l_abl.detach()
                    abl_state['pixels'] = n_pix
                    if not abl_state.get('setup_logged'):
                        abl_state['setup_logged'] = True
                        logging.info(
                            'ABL setup: lambda=%.3g warmup=%d thr=%.3g ramp=%.3f '
                            'pdb_px=%d samples=%d L_abl=%.6f'
                            % (abl_state['w'], abl_state['warmup'], abl_state['thr'],
                               s_abl, n_pix, n_smp, float(l_abl.detach())))
                else:
                    abl_state['l_abl'] = None
            if cons_state['on']:
                # 预热：第 0 轮系数 0，此时**不做**第二视角前向，与不挂该损失逐位一致；
                # 之后线性升到 1（第 warmup 轮起满权重）。
                s_w = min(1.0, epoch_num / float(cons_state['warmup']))
                if s_w > 0:
                    if cons_state['off']:
                        # 控制臂：同一张图再前向一次（不加扰动），一致性项恒为 0，
                        # 只保留「多一次前向 + BN 统计被更新一次」的效应。
                        img2 = image_batch
                    else:
                        img2 = image_batch * (1.0 + torch.randn_like(image_batch)
                                              * cons_state['sigma'])
                        if cons_state['gain'] > 0:
                            g = 1.0 + (torch.rand(image_batch.shape[0], 1, 1, 1,
                                                  device=image_batch.device) * 2.0 - 1.0) \
                                * cons_state['gain']
                            img2 = img2 * g
                    logits2 = _primary_out(model(img2))
                    if isinstance(logits2, (tuple, list)):
                        logits2 = logits2[0]
                    l2, _ = seg_loss(logits2, label_batch)
                    if cons_state['off']:
                        l_cons = torch.zeros((), device=label_batch.device)
                    else:
                        p1 = torch.softmax(logits_main, dim=1)[:, 1:2]
                        p2 = torch.softmax(logits2, dim=1)[:, 1:2]
                        l_cons = 1.0 - (2.0 * (p1 * p2).sum() + 1.0) / (p1.sum() + p2.sum() + 1.0)
                    loss = loss + s_w * (l2 + cons_state['w'] * l_cons)
                    cons_state['l_cons'] = l_cons.detach()
                else:
                    cons_state['l_cons'] = None
            if int(getattr(args, 'freqmix', 0)) > 0 \
                    and str(getattr(args, 'freqmix_mode', 'cons')) in ('cons', 'both') \
                    and float(getattr(args, 'freqmix_cons_w', 0.2)) > 0 \
                    and logits_main is not None:
                from utils_freqmix import freq_mix_batch
                img_alt = freq_mix_batch(
                    image_batch,
                    float(getattr(args, 'freqmix_ratio', 0.1)),
                    float(getattr(args, 'freqmix_lam', 0.5)),
                )
                logits_alt = _primary_out(model(img_alt))
                if isinstance(logits_alt, (tuple, list)):
                    logits_alt = logits_alt[0]
                p1 = torch.softmax(logits_main, dim=1)[:, 1:2]
                p2 = torch.softmax(logits_alt, dim=1)[:, 1:2]
                l_cons_fm = 1.0 - (2.0 * (p1 * p2).sum() + 1.0) / (p1.sum() + p2.sum() + 1.0)
                loss = loss + float(getattr(args, 'freqmix_cons_w', 0.2)) * l_cons_fm
            skip_step, nan_streak = _check_finite_or_skip(
                loss, nan_streak, nan_patience, iter_num + 1)
            if skip_step:
                # 已累积的梯度里可能带 NaN，一并清掉，避免污染下一次 optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                continue
            (loss / grad_accum).backward()
            # ABL 接线自检：第一次真正算到 ABL 项时，确认方向头确实收到了梯度
            if abl_state['on'] and abl_state['l_abl'] is not None \
                    and not abl_state['grad_checked']:
                _net = getattr(model, 'module', model)
                _head = getattr(_net, 'abl_head', None)
                if _head is None:
                    raise RuntimeError('--abl 1 但模型中找不到 abl_head（方向头未挂上）')
                _g = sum(float(p.grad.detach().abs().sum()) for p in _head.parameters()
                         if p.grad is not None)
                _n = sum(p.numel() for p in _head.parameters())
                logging.info('ABL wiring check: head_params=%d grad_abs_sum=%.3e '
                             'lambda=%.3g warmup=%d thr=%.3g pdb_px=%d'
                             % (_n, _g, abl_state['w'], abl_state['warmup'],
                                abl_state['thr'], abl_state['pixels']))
                if _g == 0.0:
                    logging.warning('ABL wiring check: 方向头梯度为 0（无边界像素或未接入损失）')
                abl_state['grad_checked'] = True

            # 梯度累积：攒够 grad_accum 个 micro-batch（或到 epoch 末尾）才更新一次
            if (i_batch + 1) % grad_accum != 0 and (i_batch + 1) != len(trainloader):
                continue
            # 梯度裁剪（对齐口径 max_norm 10.0；默认 0 = 不裁剪，既有实验不受影响）
            clip_norm = float(getattr(args, 'clip_grad', 0.0))
            if clip_norm > 0:
                clip_params = list(model.parameters()) + (
                    list(aux_loss.parameters()) if aux_loss is not None else [])
                torch.nn.utils.clip_grad_norm_(clip_params, clip_norm)
            optimizer.step()
            optimizer.zero_grad()
            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            sched = getattr(args, 'sched', 'poly')
            if sched == 'cosine':
                # A0 口径：cosine 退火到 --min_lr，按总迭代数平滑（等价于按 epoch 的 CosineAnnealingLR）
                eta_min = float(getattr(args, 'min_lr', 1e-6))
                t = min(1.0, float(iter_num) / max(1, max_iterations))
                lr_ = eta_min + 0.5 * (base_lr - eta_min) * (1.0 + math.cos(math.pi * t))
            elif sched == 'const':
                lr_ = base_lr
            elif optim_name == 'adamw':
                lr_ = base_lr          # 论文只给了 AdamW lr=1e-4，未给衰减策略 → 恒定 lr
            elif optim_name == 'adam':
                # FDFUNet 论文：cosine 退火，1e-4 → 1e-5，按 epoch 计算
                t = min(1.0, epoch_num / max(1, max_epoch - 1))
                lr_ = 1e-5 + 0.5 * (base_lr - 1e-5) * (1.0 + math.cos(math.pi * t))
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_

            iter_num = iter_num + 1
            writer.add_scalar('info/lr', lr_, iter_num)
            writer.add_scalar('info/total_loss', loss, iter_num)
            writer.add_scalar('info/loss_ce', loss_ce, iter_num)
            if l_main_bl is not None:
                writer.add_scalar('info/loss_main_bl', l_main_bl, iter_num)
            if l_sdf is not None:
                writer.add_scalar('info/loss_sdf', l_sdf, iter_num)
            if l_ds is not None:
                writer.add_scalar('info/loss_ds', l_ds, iter_num)
            if l_abl is not None:
                writer.add_scalar('info/loss_abl', l_abl, iter_num)
                writer.add_scalar('info/abl_pdb', abl_state['pixels'], iter_num)
            if cons_state['l_cons'] is not None:
                writer.add_scalar('info/loss_cons', cons_state['l_cons'], iter_num)
            rhd_parts = getattr(seg_loss, 'parts', None)
            has_parts = loss_name in ('rhd', 'cvartail', 'mom', 'bdice', 'bdou', 'skelrecall', 'rhdcvar',
                                      'chamfer', 'cpd', 'hdnext', 'tailcvar') and rhd_parts is not None
            if has_parts:
                writer.add_scalar('info/loss_%s' % loss_name, rhd_parts[2], iter_num)
                if len(rhd_parts) > 3:
                    writer.add_scalar('info/loss_%s_far' % loss_name, rhd_parts[3], iter_num)
            if has_parts and len(rhd_parts) > 3:
                parts_str = (', rhs_ce %.4f, rhs_dice %.4f, rhs_in %.4f, rhs_far %.4f'
                             % (rhd_parts[0].item(), rhd_parts[1].item(),
                                rhd_parts[2].item(), rhd_parts[3].item()))
            else:
                parts_str = '' if not has_parts else (
                    ', %s_ce %.4f, %s_dice %.4f, %s_term %.4f'
                    % (loss_name, rhd_parts[0].item(), loss_name, rhd_parts[1].item(),
                       loss_name, rhd_parts[2].item()))
            if loss_name == 'tailcvar' and rhd_parts is not None:
                writer.add_scalar('info/loss_tc_mean', rhd_parts[2], iter_num)
                writer.add_scalar('info/loss_tc_tail', rhd_parts[3], iter_num)
                parts_str = (', tc_ce %.4f, tc_dice %.4f, tc_mean %.4f, tc_tail %.4f'
                             % (rhd_parts[0].item(), rhd_parts[1].item(),
                                rhd_parts[2].item(), rhd_parts[3].item()))
            if loss_name == 'marzola' and rhd_parts is not None:
                writer.add_scalar('info/loss_gdl', rhd_parts[0], iter_num)
                writer.add_scalar('info/loss_cdl', rhd_parts[1], iter_num)
                writer.add_scalar('info/loss_bl', rhd_parts[2], iter_num)
                parts_str = (', gdl %.4f, cdl %.4f, bl %.4f'
                             % (rhd_parts[0].item(), rhd_parts[1].item(),
                                rhd_parts[2].item()))

            logging.info('iteration %d : loss : %f, loss_ce: %f%s%s%s%s%s%s%s' % (
                iter_num, loss.item(), loss_ce.item(),
                '' if l_main_bl is None else ', loss_main_bl: %f' % l_main_bl.item(),
                '' if l_sdf is None else ', loss_sdf: %f' % l_sdf.item(),
                '' if l_ds is None else ', loss_ds: %f' % l_ds.item(),
                '' if l_add is None else ', loss_add: %f' % l_add.item(),
                '' if cons_state['l_cons'] is None else
                ', loss_cons: %f' % cons_state['l_cons'].item(),
                '' if l_abl is None else
                ', loss_abl: %f (pdb %d)' % (l_abl.item(), abl_state['pixels']),
                parts_str))

            if iter_num % 20 == 0:
                vis_idx = 1 if image_batch.shape[0] > 1 else 0
                image = image_batch[vis_idx, 0:1, :, :]
                image = (image - image.min()) / (image.max() - image.min())
                writer.add_image('train/Image', image, iter_num)
                outputs = torch.argmax(torch.softmax(_primary_out(outputs), dim=1), dim=1, keepdim=True)
                writer.add_image('train/Prediction', outputs[vis_idx, ...] * 50, iter_num)
                labs = label_batch[vis_idx, ...].unsqueeze(0) * 50
                writer.add_image('train/GroundTruth', labs, iter_num)

        # 每 epoch 记录所有融合门控 gamma 的绝对值最大值，用于判断门控是否已经在学
        gamma_now = {n: p.detach().abs().max().item()
                     for n, p in model.named_parameters() if "gamma" in n}
        if gamma_now:
            logging.info("epoch %d gamma absmax: %s" % (
                epoch_num + 1, {k: round(v, 6) for k, v in gamma_now.items()}))
            for k, v in gamma_now.items():
                writer.add_scalar('fusion/' + k, v, epoch_num + 1)

        if isinstance(aux_loss, UncertaintyWeightedCEDice):
            # 记录学到的 log σ²（权重 = 0.5·e^{-s}），用于判断自适应权重往哪边偏
            s_ce = aux_loss.log_var_ce.item()
            s_dice = aux_loss.log_var_dice.item()
            logging.info("epoch %d uncertainty: logvar_ce=%.4f logvar_dice=%.4f "
                         "(w_ce=%.4f w_dice=%.4f)" % (
                             epoch_num + 1, s_ce, s_dice,
                             0.5 * np.exp(-s_ce), 0.5 * np.exp(-s_dice)))

        if valloader is not None:
            # best-val 选模：验证集逐样本 Dice 均值（与 A0 复现包的 selection 口径一致）
            model.eval()
            v_sum, v_cnt = 0.0, 0
            with torch.no_grad():
                for vb in valloader:
                    v_img = vb['image'].cuda().float()
                    v_lab = vb['label'].cuda().float()
                    if v_lab.dim() == 4:      # [B,1,H,W] -> [B,H,W]
                        v_lab = v_lab[:, 0]
                    v_out = model(v_img)
                    v_prob = torch.softmax(_primary_out(v_out), dim=1)[:, 1] >= 0.5
                    v_gt = v_lab > 0.5
                    v_inter = float(torch.logical_and(v_prob, v_gt).sum())
                    v_den = float(v_prob.sum() + v_gt.sum())
                    v_sum += 1.0 if v_den == 0 else 2.0 * v_inter / v_den
                    v_cnt += 1
            model.train()
            if getattr(model, '_freeze_active', False):
                sync_frozen_eval(model)
            v_dice = v_sum / max(v_cnt, 1)
            val_features.append({"epoch": epoch_num + 1, "val_dice": v_dice})
            with open(val_curve_path, "w", newline="", encoding="utf-8") as f:
                val_writer = csv.writer(f)
                val_writer.writerow(["epoch", "val_dice"])
                for item in val_features:
                    val_writer.writerow([item["epoch"], "%.6f" % item["val_dice"]])
            improved = v_dice > best_val_dice
            if improved:
                best_val_dice, best_val_epoch = v_dice, epoch_num + 1
                torch.save(model.state_dict(), os.path.join(snapshot_path, 'best_model.pth'))
            logging.info("epoch %d val curve: dice=%.2f%%%s" % (
                epoch_num + 1, v_dice * 100, ' (best -> best_model.pth)' if improved else ''))

        if testloader is not None and args.eval_test_every > 0 and (
                (epoch_num + 1) % args.eval_test_every == 0 or epoch_num >= max_epoch - 1):
            _, summary = _eval_test(model, testloader, args.root_path)
            curve_rows.append({
                "epoch": epoch_num + 1,
                "dice": summary["dice"]["mean"],
                "assd": summary["assd"]["mean"],
                "hd95": summary["hd95"]["mean"],
                "hd": summary["hd"]["mean"],
                "abs_delta_area": summary["abs_delta_area"]["mean"],
            })
            with open(curve_path, "w", newline="", encoding="utf-8") as f:
                curve_writer = csv.DictWriter(
                    f, fieldnames=["epoch", "dice", "assd", "hd95", "hd", "abs_delta_area"])
                curve_writer.writeheader()
                curve_writer.writerows(curve_rows)
            row = curve_rows[-1]
            logging.info("epoch %d test curve: dice=%.2f%% assd=%.3f hd=%.2f hd95=%.2f |dA|=%.1f" % (
                epoch_num + 1, row["dice"] * 100, row["assd"], row["hd"],
                row["hd95"], row["abs_delta_area"]))

        save_interval = 50  # int(max_epoch/6)
        if epoch_num > int(max_epoch / 2) and (epoch_num + 1) % save_interval == 0:
            save_mode_path = os.path.join(snapshot_path, 'epoch_' + str(epoch_num) + '.pth')
            torch.save(model.state_dict(), save_mode_path)
            logging.info("save model to {}".format(save_mode_path))

        if epoch_num >= max_epoch - 1:
            save_mode_path = os.path.join(snapshot_path, 'epoch_' + str(epoch_num) + '.pth')
            torch.save(model.state_dict(), save_mode_path)
            logging.info("save model to {}".format(save_mode_path))
            iterator.close()
            break

    writer.close()

    # 显存峰值落日志（2026-11-21）：12GB 卡上 bs8 的 dec_WRMM 臂曾到 reserved 11.4 GiB，
    # 事后靠这段就能判断某条臂是否已经在换页区里跑，不必再去猜。
    if torch.cuda.is_available():
        logging.info('cuda peak: allocated %.0f MiB, reserved %.0f MiB' % (
            torch.cuda.max_memory_allocated() / 2**20,
            torch.cuda.max_memory_reserved() / 2**20))

    if valloader is not None and best_val_epoch > 0:
        best_path = os.path.join(snapshot_path, 'best_model.pth')
        model.load_state_dict(torch.load(best_path))
        logging.info('select_val: 载入 best-val 权重 epoch %d val_dice=%.2f%%' % (
            best_val_epoch, best_val_dice * 100))

    if args.dataset == 'Carotid':
        from torch.utils.data import DataLoader as _DL
        from metrics_carotid import compute_case_metrics, original_grid_pair, summarize
        test_set = CarotidDataset(root=args.root_path, list_file=os.path.join(split_dir, "test.txt"),
                                  split="test", img_size=args.img_size,
                                  align_proto=bool(getattr(args, 'align_proto', 0)),
                                  a0_proto=bool(getattr(args, 'a0_prep', 0)))
        testloader = _DL(test_set, batch_size=1, shuffle=False, num_workers=args.num_workers)
        model.eval()
        records = []
        with torch.no_grad():
            for batch in testloader:
                outputs = model(batch['image'].cuda())
                logits = _primary_out(outputs)
                pred = torch.argmax(logits, dim=1).cpu().numpy()[0]
                pred_o, gt_o, spacing = original_grid_pair(pred, args.root_path, batch['case'][0])
                record = compute_case_metrics(pred_o, gt_o, spacing=spacing)
                record['case'] = batch['case'][0]
                records.append(record)
        summary = summarize(records)
        with open(os.path.join(snapshot_path, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
            writer_csv = csv.DictWriter(f, fieldnames=["case", "dice", "assd", "hd95", "hd",
                                                       "delta_area", "iou", "recall", "precision"])
            writer_csv.writeheader()
            writer_csv.writerows(records)
        logging.info("test summary: dice=%.2f%%±%.2f%% assd=%.3f±%.3f hd=%.2f±%.2f hd95=%.2f±%.2f "
                     "dA=%.1f±%.1f |dA|=%.1f" % (
                         summary["dice"]["mean"] * 100, summary["dice"]["std"] * 100,
                         summary["assd"]["mean"], summary["assd"]["std"],
                         summary["hd"]["mean"], summary["hd"]["std"],
                         summary["hd95"]["mean"], summary["hd95"]["std"],
                         summary["delta_area"]["mean"], summary["delta_area"]["std"],
                         summary["abs_delta_area"]["mean"]))
    return "Training Finished!"


def _postproc_mask(pred, mode):
    """测试期后处理：保留最大连通域 / 再填洞。GT 全为单连通域，可安全使用。"""
    from scipy import ndimage
    p = pred.astype(np.uint8)
    if mode == 'none':
        return p
    lab, n = ndimage.label(p)
    if n > 1:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        p = (lab == int(sizes.argmax())).astype(np.uint8)
    if mode == 'largest_fill':
        p = ndimage.binary_fill_holes(p).astype(np.uint8)
    return p


def eval_checkpoint_postproc(args, model):
    """只做 test 评估：加载 --eval_ckpt，对比原始 / 最大连通域 / 最大连通域+填洞。"""
    from datasets.dataset_carotid import CarotidDataset
    from metrics_carotid import compute_case_metrics, summarize

    split_dir = os.path.join(args.list_dir, args.subset)
    ds = CarotidDataset(root=args.root_path, list_file=os.path.join(split_dir, 'test.txt'),
                        split='test', img_size=args.img_size,
                        align_proto=bool(getattr(args, 'align_proto', 0)),
                        a0_proto=bool(getattr(args, 'a0_prep', 0)))
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    model.load_state_dict(torch.load(args.eval_ckpt))
    model.eval()

    modes = ('none', 'largest', 'largest_fill')
    acc = {m: [] for m in modes}
    with torch.no_grad():
        for batch in dl:
            logits = _primary_out(model(batch['image'].cuda()))
            pred = torch.argmax(logits, dim=1).cpu().numpy()[0]
            for m in modes:
                pm = _postproc_mask(pred, m)
                pred_o, gt_o, spacing = original_grid_pair(pm, args.root_path, batch['case'][0])
                rec = compute_case_metrics(pred_o, gt_o, spacing=spacing)
                rec['case'] = batch['case'][0]
                acc[m].append(rec)

    for m in modes:
        s = summarize(acc[m])
        print('postproc %-12s dice=%.2f assd=%.4f hd=%.4f hd95=%.4f n=%d' % (
            m, s['dice']['mean'] * 100, s['assd']['mean'], s['hd']['mean'],
            s['hd95']['mean'], len(acc[m])))

    # TAFT 难例选择：把 none 模式的逐病例指标落盘，供生成 hard/replay 列表
    import csv as _csv
    _out = os.path.join('logs', 'queue', 'taft_select_%s.csv' % args.subset)
    with open(_out, 'w', newline='', encoding='utf-8') as _f:
        _w = _csv.DictWriter(_f, fieldnames=['case', 'dice', 'assd', 'hd95', 'hd',
                                             'delta_area', 'iou', 'recall', 'precision'])
        _w.writeheader()
        _w.writerows(acc['none'])
    print('[taft_select] wrote %s n=%d' % (_out, len(acc['none'])))

