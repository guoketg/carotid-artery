import hashlib
import logging
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from medpy import metric
from scipy.ndimage import zoom
import torch.nn as nn
import SimpleITK as sitk


class BoundaryWeightedCELoss(nn.Module):
    """边界带加权交叉熵（颈动脉超声领域适配，只依赖 GT，不依赖图像细节）。

    权重 w = 1 + lam * band，band 由 GT 前景的膨胀-腐蚀差得到并加宽到 ±radius 像素。
    图像整体模糊、管壁不可分辨，误差主要落在 GT 边界附近，这里显式抬升该区域的损失。
    """

    def __init__(self, lam=3.0, radius=2):
        super(BoundaryWeightedCELoss, self).__init__()
        self.lam = lam
        self.radius = radius

    def forward(self, logits, label):
        fg = (label > 0).float().unsqueeze(1)
        dil = F.max_pool2d(fg, 3, 1, 1)
        ero = 1.0 - F.max_pool2d(1.0 - fg, 3, 1, 1)
        band = (dil - ero).clamp(0, 1)
        k = 2 * self.radius + 1
        band = F.max_pool2d(band, k, 1, self.radius).squeeze(1)
        weight = 1.0 + self.lam * band
        ce = F.cross_entropy(logits, label.long(), reduction='none')
        return (ce * weight).mean()


def far_fp_loss(logits, label, margin=10):
    """远离真值的假阳性惩罚：预测前景落在「GT 膨胀 margin 像素」之外的质量占比。

    实测 GT 是半宽约 19 px 的厚块，断裂/漂浮小岛才是 HD95 尾部误差的主要来源，
    这一项专门压这类远离 GT 的假阳性；不需要任何图像细节假设。
    """
    prob = torch.softmax(logits, dim=1)[:, 1:2]
    gt = (label > 0).float().unsqueeze(1)
    reach = gt
    for _ in range(int(margin)):
        reach = F.max_pool2d(reach, 3, 1, 1)
    far = 1.0 - reach
    return (prob * far).sum() / (prob.sum() + 1e-6)


def area_consistency_loss(logits, label):
    """面积一致性：|预测前景面积 − 真值面积| / 真值面积，抑制 DeltaArea 漂移。"""
    prob = torch.softmax(logits, dim=1)[:, 1:2]
    gt = (label > 0).float().unsqueeze(1)
    return (prob.sum() - gt.sum()).abs() / (gt.sum() + 1e-6)


class BCEWIoULoss(nn.Module):
    """Syn-Net（JBHI 2025）的 BCE + weighted IoU。

    论文未给权重定义，这里取 w = 1 + 5·|gt − mean(gt)|（前景抬权、与前景面积无关）。
    输出 (BCE + wIoU) / 2，与 `mean(BCE + wIoU)` 同量纲。
    """

    def __init__(self, alpha=5.0):
        super(BCEWIoULoss, self).__init__()
        self.alpha = alpha

    def forward(self, logits, label):
        prob = torch.softmax(logits, dim=1)[:, 1:2]
        gt = (label > 0).float().unsqueeze(1)
        w = 1.0 + self.alpha * (gt - gt.mean(dim=(2, 3), keepdim=True)).abs()
        bce = F.binary_cross_entropy(prob, gt, weight=w, reduction='mean')
        inter = (prob * gt * w).sum()
        union = (prob * w + gt * w - prob * gt * w).sum()
        return 0.5 * (bce + (1.0 - inter / (union + 1e-6)))


class FocalLoss(nn.Module):
    """Focal Loss（Lin et al. 2017）：γ=2、α=0.25，压易分像素的权重。

    作为损失基线使用，与 Dice 各占 0.5，仅替换 CE 项，其余训练口径与 §0 完全一致。
    """

    def __init__(self, gamma=2.0, alpha=0.25):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, label):
        prob = torch.softmax(logits, dim=1)[:, 1]
        gt = (label > 0).float()
        pt = prob * gt + (1.0 - prob) * (1.0 - gt)
        at = self.alpha * gt + (1.0 - self.alpha) * (1.0 - gt)
        return (-at * (1.0 - pt).pow(self.gamma) * pt.clamp_min(1e-6).log()).mean()


class TverskyLoss(nn.Module):
    """Tversky Loss（Salehi et al. 2017）：α=0.3、β=0.7，偏向召回。

    颈动脉斑块欠分割比过分割更常见，取 β>α；该项自身已含区域重合，不再叠加 Dice。
    """

    def __init__(self, alpha=0.3, beta=0.7, smooth=1e-5):
        super(TverskyLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, logits, label):
        prob = torch.softmax(logits, dim=1)[:, 1]
        gt = (label > 0).float()
        tp = (prob * gt).sum()
        fp = (prob * (1.0 - gt)).sum()
        fn = ((1.0 - prob) * gt).sum()
        return 1.0 - (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)


def _signed_distance(gt):
    """GT 的有符号距离图：内部为负、外部为正，按图像边长归一化到 ~[0,1]。"""
    import numpy as np
    from scipy import ndimage as ndi

    g = gt.astype(bool)
    if not g.any():
        return np.ones_like(g, dtype=np.float32)
    inner = ndi.distance_transform_edt(g)
    outer = ndi.distance_transform_edt(~g)
    phi = np.where(g, -inner, outer).astype(np.float32)
    return phi / float(max(g.shape))


def cvar_distance_tail_loss(logits, label, q=0.1, d0=10.0, cap=3.0, d_offset=0.0):
    """距离尾部损失（CVaR-DSL）：只优化最差 q% 的「距离加权不一致」。

    e(x) = |p(x) − gt(x)| · clamp((D(x) − d_offset)_+ / d0, max=cap)
      D = 到 GT 边界的距离（像素，|有符号距离图|）
    再对每张切片取 e 最大的 q% 的均值（CVaR），最后按 batch 平均。

    d_offset（2026-11-29 新增，默认 0 逐位不变）：把距离轴平移 I 像素，只保留
    「超出 I 之外」的错误。与 RHD 的窗口（d+ 在 I 处截断、窗口外梯度为 0）配合时，
    0~I 由 RHD 负责、>I 由本项负责，两项作用在不相交的像素集合上，避免同一批
    像素被重复计权（这正是 RHD×结构项叠加互覆的已知成因）。

    动机：HD 是 max 型泛函，而 CE / Dice / 边界加权 / 面积 / 远假阳全是 mean 型聚合，
    对尾部不敏感（阶段 0 离线验证：均值代理与 HD 的 rho=0.69~0.75，
    top10% 代理 rho=0.86~0.90，控制均值后仍有 0.77 的偏相关）。
    q=1 时逼近单侧 HD，q=100 时退化为均值型距离项。
    """
    import numpy as np

    prob = torch.softmax(logits, dim=1)[:, 1]
    gt = (label > 0).float()
    gtn = gt.detach().cpu().numpy().astype(bool)
    dist = []
    for g in gtn:
        if not g.any():
            dist.append(np.zeros_like(g, dtype=np.float32))
            continue
        phi = _signed_distance(g) * float(max(g.shape))  # 还原成像素距离
        dist.append(np.abs(phi).astype(np.float32))
    d = torch.from_numpy(np.stack(dist)).to(prob.device).float()

    e = torch.abs(prob - gt) * (((d - float(d_offset)).clamp(min=0.0)) / d0).clamp(max=cap)
    b, h, w = e.shape
    k = max(1, int(round(h * w * float(q))))
    vals = torch.topk(e.reshape(b, -1), k, dim=1).values
    valid = (gt.reshape(b, -1).sum(dim=1) > 0).float()
    per = vals.mean(dim=1) * valid
    return per.sum() / valid.sum().clamp(min=1.0)


def positive_distance_map_2d(x, iters=2):
    """可微正距离剖面 d+（区域 HD 损失 #82，2D 版）。

    对应官方实现（lisaGUZZI/HD-Loss）的 SoftErosion3D + PositiveDistanceMap：
        d+(p) = -erode(1-p, I)
    每次「腐蚀」在 3x3 邻域对 1-p 连乘（含中心 9 项，对应 3D 的 26/27 连通），
    乘性形式处处可导；外边界补 1（图像外视为背景，不在边界处收缩）。
    单次腐蚀记 im_k = erosion^k(1-x)，返回 Σ_{k=0}^{I-1} im_k，
    二值输入下等于到前景的棋盘距离，并在 I 处截断。

    参数 x 可为 bool 或概率（B,1,H,W），返回同形状 float。
    """
    im = 1.0 - x.float()
    total = torch.zeros_like(im)
    for _ in range(int(iters)):
        total = total + im
        p = F.pad(im, (1, 1, 1, 1), mode='constant', value=1.0)
        win = p.unfold(2, 3, 1).unfold(3, 3, 1)          # (B,C,H,W,3,3)
        im = win.prod(dim=-1).prod(dim=-1)
    return total


def _edt_to_foreground(mask_bool, empty_value=0.0, spacing=(1.0, 1.0)):
    """到前景的精确欧氏距离（前景内为 0），(B,H,W) bool → (B,H,W) float32。

    与 `_signed_distance` 的区别：后者是「到边界的距离」（内部也有正值），
    这里要的是「到另一侧区域有多远」——深处正确的像素必须拿 0，否则会把
    标注内部的像素也当成远端误差参与排序。

    empty_value：该切片前景为空时的填充距离。预测侧必须给一个大值，
    否则「什么都不预测」会让两侧距离同时为 0，损失出现平凡全局最小。
    """
    import numpy as np
    from scipy import ndimage as ndi

    out = np.full(mask_bool.shape, float(empty_value), dtype=np.float32)
    for i, m in enumerate(mask_bool):
        if m.any():
            out[i] = ndi.distance_transform_edt(~m, sampling=spacing).astype(np.float32)
    return out


def _rhd_topk(prob, gt, term='sym', k=64, tau=0.5, scale=16.0, eps=1e-6,
              shape='linear', cap=32.0, spacing_yx=1.0, return_per=False):
    """RHD 的 top-k 剖面（2026-11-30）：漏检侧与错检侧**各自**取最远 k 个像素。

    与 mean / tail 三个剖面的根本差别是**分母**：
      mean 的分母是整侧前景质量（约 1000~3000 px），tail 的分母是误差区质量，
      两者都让「最坏那一个」只拿到 1/N 的权重；这里分母是固定的 k，
      单个远端像素的权重是 1/k，与前景多大、误差区多宽完全无关。

    与 CVaR（utils.cvar_distance_tail_loss）的三处差别：
      1. 排序键是**纯距离** D，不是 e = |p−gt|·D。CVaR 按乘积排序，近处高置信
         错误会挤掉真正的远端，这是 rhdcvar 四臂 rhs_far 趋零的直接成因。
      2. 错检（FP）与漏检（FN）**分开各取 k 个**，不混在同一个榜单里竞争。
      3. 距离**不封顶**（CVaR 的 cap=3·d0=30 px 把 30 px 外一律视为等价，
         而 HD 恰由最远那一点决定）。

    算式（两侧对称，逐像素、梯度可达任意远，不需要软腐蚀）：
      FP 候选 = {pred>tau} ∩ {gt=0}，按 D_gt  = EDT(到标注前景) 取 top-k
      FN 候选 = {gt=1}   ∩ {pred≤tau}，按 D_pred = EDT(到预测前景) 取 top-k
      fp = (1/k)·Σ_{top-k} (D_gt/scale)·prob        → 压低最远错检的概率
      fn = (1/k)·Σ_{top-k} (D_pred/scale)·(1−prob)  → 抬高最远漏检的概率
    排序键与候选集都 detach（硬选择，同 OHEM），梯度只经由 prob 回流。
    分母固定为 k：候选不足 k 个时损失自然变小，「错得少」本身就被奖励。
    两侧互为护栏——只压 FP 会让预测收缩，但收缩立刻抬高 FN 侧的最远距离。

    term: sym = 0.5(fp+fn)；ah = max(fp,fn)。h 不适用（本剖面已是硬尾部）。
    返回值为「最坏 k 个误差的平均距离 / scale」，量纲是份额而非 px。
    """
    import numpy as np

    if term not in ('sym', 'ah'):
        raise ValueError('profile=topk 只支持 term=sym/ah，收到 %r' % (term,))
    b, _, h, w = prob.shape
    hard = (prob[:, 0] > tau).detach()
    gtb = gt[:, 0] > 0
    # AADL（2026-12-02）：224 网格的纵向/横向物理间距比 sy/sx。
    # 原始像素是正方形，resize 到 224 后纵向 1 px 只代表 0.665 倍横向物理距离；
    # spacing=(sy/sx, 1.0) 让 EDT 按 mm 比例计距，与 HD/ASSD 的评价口径对齐。
    spacing = (float(spacing_yx), 1.0)
    far_fill = float(max(h * float(spacing_yx), w))

    with torch.no_grad():
        d_gt = torch.from_numpy(
            _edt_to_foreground(gtb.detach().cpu().numpy().astype(bool),
                               spacing=spacing)
        ).to(prob.device)
        d_pred = torch.from_numpy(
            _edt_to_foreground(hard.cpu().numpy().astype(bool),
                               empty_value=far_fill, spacing=spacing)
        ).to(prob.device)
        fp_mask = hard & (~gtb)
        fn_mask = gtb & (~hard)

    p1 = prob[:, 0]

    def _side(dist, mask, push):
        # 非候选位置置 -1，保证 topk 只会落在真正的误差像素上
        key = torch.where(mask, dist, torch.full_like(dist, -1.0))
        kk = min(int(k), h * w)
        val, idx = torch.topk(key.reshape(b, -1), kk, dim=1)
        hit = (val >= 0).float()                      # 候选不足 k 个时补零
        d_sel = val.clamp(min=0.0)
        # 距离 → 权重的形状（2026-11-30）。排序始终用纯距离 d_sel，
        # 形状只改「入选之后罚多重」，不改「谁入选」，两者解耦。
        r = d_sel / float(scale)
        if shape == 'linear':
            wgt = r
        elif shape == 'sqrt':
            wgt = r.sqrt()
        elif shape == 'log':
            wgt = torch.log1p(r)
        elif shape == 'cap':
            wgt = d_sel.clamp(max=float(cap)) / float(scale)
        elif shape == 'unit':
            wgt = torch.ones_like(r)                  # 只按距离选，罚一样重（纯 OHEM）
        else:
            raise ValueError('未知 topk shape %r' % (shape,))
        push_sel = torch.gather(push.reshape(b, -1), 1, idx)
        return (wgt * push_sel * hit).sum(dim=1) / float(kk)

    fp = _side(d_gt, fp_mask, p1)
    fn = _side(d_pred, fn_mask, 1.0 - p1)
    per = 0.5 * (fp + fn) if term == 'sym' else torch.maximum(fp, fn)
    valid = (gtb.reshape(b, -1).sum(dim=1) > 0).float()
    if return_per:
        return per * valid
    return (per * valid).sum() / valid.sum().clamp(min=1.0)


def boundary_ot_loss(logits, label, k=256, tau=16.0, eps=0.1, iters=20,
                     spacing_yx=1.0, mass_tau=None, cost_mode='clamp', term='sym',
                     hard_gt=False):
    """软边界最优传输损失（OTBL，2026-12-02）。

    直接匹配「预测边界点集」与「GT 边界点集」的分布：
      1. 预测边界 b_p = p − minpool3x3(p)，GT 边界 b_g = gt − minpool3x3(gt)；
      2. 两侧各取响应最大的 k 个边界像素，坐标固定，质量用边界响应归一；
      3. 代价 C = ||P−G|| / 对角线，按 tau 截断到 [0,1]（有界，避免单个远端像素主导）；
      4. Sinkhorn 求传输计划 T，损失 = Σ T·C。
    梯度只经预测边界质量 a 回流到选中的边界像素；GT 侧不带梯度。
    目标是对齐 ASSD/HD 的边界分布，而不是像 RHD 那样用无界距离挖最远点。

    mass_tau=None 为平衡 OT（历史 OTBL 口径）；给 float 时改为 unbalanced OT
    （Chizat et al. 2017），边缘约束用 KL 松弛，缩放指数 mass_tau/(mass_tau+eps)。
    这样多余/缺失的边界质量可以被丢弃，而不是强行配对，适合假阳岛与远端漏检。

    cost_mode='soft' 时用 1−exp(−d/τ) 替代硬截断 min(d/τ,1)，保留远近排序；
    term='fp'/'fn'/'max' 时改用半松弛单边 OT（soft-min 指派），分别罚
    预测边界多余点 / GT 边界漏配点 / 两者取最大（最贴 HD）。
    """
    if logits.shape[1] == 1:
        prob = torch.sigmoid(logits)
    else:
        prob = torch.softmax(logits, dim=1)[:, 1:2]
    if label.dim() == 4:
        gt = (label[:, :1] > 0.5).float()
    else:
        gt = (label[:, None] > 0.5).float()

    def _bnd(m):
        mn = -F.max_pool2d(-m, kernel_size=3, stride=1, padding=1)
        return (m - mn).clamp(min=0.0)

    bp = _bnd(prob)
    bg = _bnd(gt)
    b, _, h, w = prob.shape
    kk = min(int(k), h * w)
    wp, ip = torch.topk(bp.flatten(1), kk, dim=1)
    wg, ig = torch.topk(bg.flatten(1), kk, dim=1)

    ys = torch.arange(h, device=prob.device, dtype=prob.dtype) * float(spacing_yx)
    xs = torch.arange(w, device=prob.device, dtype=prob.dtype)
    yy = ys.view(1, h, 1).expand(b, h, w).reshape(b, -1)
    xx = xs.view(1, 1, w).expand(b, h, w).reshape(b, -1)
    coords = torch.stack([yy, xx], dim=-1)
    P = torch.gather(coords, 1, ip.unsqueeze(-1).expand(-1, -1, 2))
    G = torch.gather(coords, 1, ig.unsqueeze(-1).expand(-1, -1, 2))

    diag = math.sqrt((h * float(spacing_yx)) ** 2 + w ** 2)
    C = torch.cdist(P, G) / diag
    uC = C / max(float(tau) / diag, 1e-6)
    if cost_mode == 'soft':
        C = 1.0 - torch.exp(-uC)
    else:
        C = torch.clamp(uC, max=1.0)

    a = wp / (wp.sum(dim=1, keepdim=True) + 1e-6)
    bmass = wg / (wg.sum(dim=1, keepdim=True) + 1e-6)
    if term == 'sym':
        Kmat = torch.exp(-C / float(eps))
        u = torch.ones_like(a)
        v = torch.ones_like(bmass)
        if mass_tau is None:
            for _ in range(int(iters)):
                u = a / (torch.bmm(Kmat, v.unsqueeze(-1)).squeeze(-1) + 1e-6)
                v = bmass / (torch.bmm(Kmat.transpose(1, 2), u.unsqueeze(-1)).squeeze(-1) + 1e-6)
        else:
            expo = float(mass_tau) / (float(mass_tau) + float(eps))
            for _ in range(int(iters)):
                u = (a / (torch.bmm(Kmat, v.unsqueeze(-1)).squeeze(-1) + 1e-6)).clamp_min(1e-12).pow(expo)
                if hard_gt:
                    # 半松弛：GT 边缘硬约束（保证每个 GT 边界点被覆盖），只放松预测侧
                    v = bmass / (torch.bmm(Kmat.transpose(1, 2), u.unsqueeze(-1)).squeeze(-1) + 1e-6)
                else:
                    v = (bmass / (torch.bmm(Kmat.transpose(1, 2), u.unsqueeze(-1)).squeeze(-1) + 1e-6)).clamp_min(1e-12).pow(expo)
        T = u.unsqueeze(-1) * Kmat * v.unsqueeze(1)
        ot = (T * C).sum(dim=(1, 2))
    else:
        # 半松弛单边指派：对侧用「质量加权 soft-min」求距离，梯度经预测边界质量 a 回流。
        log_a = torch.log(a + 1e-12)
        log_b = torch.log(bmass + 1e-12)
        l_fp = (a * (-float(eps) * torch.logsumexp(log_b.unsqueeze(1) - C / float(eps), dim=2))).sum(dim=1)
        l_fn = (bmass * (-float(eps) * torch.logsumexp(log_a.unsqueeze(-1) - C / float(eps), dim=1))).sum(dim=1)
        if term == 'fp':
            ot = l_fp
        elif term == 'fn':
            ot = l_fn
        elif term == 'max':
            ot = torch.maximum(l_fp, l_fn)
        else:
            raise ValueError('未知 term %r' % (term,))
    valid = (bg.flatten(1).sum(dim=1) > 0).float()
    return (ot * valid).sum() / valid.sum().clamp(min=1.0)


def boundary_mmd_loss(logits, label, k=256, sigma=0.1, spacing_yx=1.0):
    """边界点集上的 MMD（核两样本检验，2026-12-03）。

    与 OTBL 的区别：不做质量搬运，直接比较两组边界点在 RKHS 中的均值嵌入；
    用边界响应作质量权重，梯度经权重回传，不需要 Sinkhorn 迭代。
    sigma 为归一化坐标下的高斯核带宽。
    """
    prob, gt = _prob_gt_binary(logits, label)
    bp = _soft_boundary_map(prob)
    bg = _soft_boundary_map(gt)
    b, _, h, w = prob.shape
    kk = min(int(k), h * w)
    wp, ip = torch.topk(bp.flatten(1), kk, dim=1)
    wg, ig = torch.topk(bg.flatten(1), kk, dim=1)
    aw = wp / wp.sum(dim=1, keepdim=True).clamp(min=1e-6)
    bw = wg / wg.sum(dim=1, keepdim=True).clamp(min=1e-6)

    sy = float(spacing_yx)
    diag = math.sqrt((h * sy) ** 2 + float(w) ** 2)
    scale_y = sy / diag
    scale_x = 1.0 / diag

    def _coords(idx):
        y = (idx // w).float() * scale_y
        x = (idx % w).float() * scale_x
        return torch.stack([y, x], dim=-1)

    p = _coords(ip)
    g = _coords(ig)
    dpp = torch.cdist(p, p).pow(2)
    dgg = torch.cdist(g, g).pow(2)
    dpg = torch.cdist(p, g).pow(2)
    gamma = 1.0 / (2.0 * float(sigma) ** 2)
    kpp = torch.exp(-gamma * dpp)
    kgg = torch.exp(-gamma * dgg)
    kpg = torch.exp(-gamma * dpg)
    mmd2 = (torch.einsum('bi,bij,bj->b', aw, kpp, aw)
            + torch.einsum('bi,bij,bj->b', bw, kgg, bw)
            - 2.0 * torch.einsum('bi,bij,bj->b', aw, kpg, bw))
    valid = (bg.flatten(1).sum(dim=1) > 0).float()
    return (mmd2.clamp(min=0.0) * valid).sum() / valid.sum().clamp(min=1.0)


def active_contour_loss(logits, label=None, spacing_yx=1.0, eps=1e-6):
    """Active contour 长度项（2026-12-03）：周长/面积比，鼓励紧凑边界。

    与距离/OT 无关，直接对预测边界的几何长度做惩罚；分母用面积归一化，
    避免整体收缩。假阳岛会抬高周长但不增加多少面积，因此该项主要压孤立岛。
    """
    prob, _ = _prob_gt_binary(logits, label)
    sy = float(spacing_yx)
    dy = (prob[:, :, 1:, :] - prob[:, :, :-1, :]).abs().mean(dim=(1, 2, 3)) * sy
    dx = (prob[:, :, :, 1:] - prob[:, :, :, :-1]).abs().mean(dim=(1, 2, 3))
    per = dy + dx
    area = prob.mean(dim=(1, 2, 3))
    return (per / (area + eps)).mean()


def _prob_gt_binary(logits, label):
    if logits.shape[1] == 1:
        prob = torch.sigmoid(logits)
    else:
        prob = torch.softmax(logits, dim=1)[:, 1:2]
    if label.dim() == 4:
        gt = (label[:, :1] > 0.5).float()
    else:
        gt = (label[:, None] > 0.5).float()
    return prob, gt


def _soft_boundary_map(m):
    mn = -F.max_pool2d(-m, kernel_size=3, stride=1, padding=1)
    return (m - mn).clamp(min=0.0)


def _boundary_points(logits, label, k=256, spacing_yx=1.0):
    """取边界响应最强的 k 个点，返回归一化坐标、归一化质量权重和 GT 边界图。"""
    prob, gt = _prob_gt_binary(logits, label)
    bp = _soft_boundary_map(prob)
    bg = _soft_boundary_map(gt)
    b, _, h, w = prob.shape
    kk = min(int(k), h * w)
    wp, ip = torch.topk(bp.flatten(1), kk, dim=1)
    wg, ig = torch.topk(bg.flatten(1), kk, dim=1)
    aw = wp / wp.sum(dim=1, keepdim=True).clamp(min=1e-6)
    bw = wg / wg.sum(dim=1, keepdim=True).clamp(min=1e-6)
    sy = float(spacing_yx)
    diag = math.sqrt((h * sy) ** 2 + float(w) ** 2)

    def _coords(idx):
        y = (idx // w).float() * (sy / diag)
        x = (idx % w).float() * (1.0 / diag)
        return torch.stack([y, x], dim=-1)

    return _coords(ip), aw, _coords(ig), bw, bg


def boundary_bures_loss(logits, label, k=256, spacing_yx=1.0, reg=1e-4,
                        mode='both'):
    """Bures-Wasserstein（高斯 OT，2026-12-03）：匹配边界点集的均值与协方差。

    闭式解，无 Sinkhorn 迭代；均值项管整体偏移，协方差项管形状/尺度。
    mode='mean'/'cov' 用于机制消融。
    """
    p, a, g, b, bg = _boundary_points(logits, label, k=k, spacing_yx=spacing_yx)
    mp = (a.unsqueeze(-1) * p).sum(dim=1)
    mg = (b.unsqueeze(-1) * g).sum(dim=1)
    dp = p - mp.unsqueeze(1)
    dg = g - mg.unsqueeze(1)
    eye = torch.eye(2, device=p.device).unsqueeze(0) * float(reg)
    cp = torch.einsum('bi,bij,bik->bjk', a, dp, dp) + eye
    cg = torch.einsum('bi,bij,bik->bjk', b, dg, dg) + eye

    def _sqrtm(s):
        ev, evec = torch.linalg.eigh(s)
        return evec @ torch.diag_embed(ev.clamp(min=0.0).sqrt()) @ evec.transpose(-1, -2)

    sp = _sqrtm(cp)
    m = sp @ cg @ sp
    ev_m = torch.linalg.eigvalsh(m).clamp(min=0.0)
    trace_term = (cp.diagonal(dim1=-2, dim2=-1).sum(-1)
                  + cg.diagonal(dim1=-2, dim2=-1).sum(-1)
                  - 2.0 * ev_m.sqrt().sum(-1))
    mean_term = ((mp - mg) ** 2).sum(-1)
    if mode == 'mean':
        loss = mean_term
    elif mode == 'cov':
        loss = trace_term
    else:
        loss = mean_term + trace_term
    valid = (bg.flatten(1).sum(dim=1) > 0).float()
    return (loss * valid).sum() / valid.sum().clamp(min=1.0)


def boundary_maxsliced_loss(logits, label, k=256, spacing_yx=1.0,
                            dirs=32, grid=64):
    """Max-sliced Wasserstein（2026-12-03）：随机方向投影，取最差方向的 1D OT。

    1D 分位数用加权经验 CDF 插值，梯度经权重回传；不依赖 Sinkhorn。
    """
    p, a, g, b, bg = _boundary_points(logits, label, k=k, spacing_yx=spacing_yx)
    dev = p.device
    ang = torch.linspace(0.0, math.pi, int(dirs) + 1, device=dev)[:-1]
    d = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)  # (D,2)
    qgrid = ((torch.arange(int(grid), device=dev, dtype=p.dtype) + 0.5) / float(grid))

    def _quantiles(x, w):
        proj = x @ d.t()  # (B,k,D)
        ps, idx = torch.sort(proj, dim=1)
        ws = torch.gather(w.unsqueeze(-1).expand(-1, -1, d.shape[0]), 1, idx)
        cum = torch.cumsum(ws, dim=1).clamp(max=1.0)
        ps = ps.transpose(1, 2).contiguous()   # (B,D,k)
        cum = cum.transpose(1, 2).contiguous()
        q = qgrid.view(1, 1, -1).expand(p.shape[0], d.shape[0], -1).contiguous()
        j = torch.searchsorted(cum, q, right=True).clamp(1, ps.shape[-1] - 1)
        c0 = torch.gather(cum, 2, j - 1)
        c1 = torch.gather(cum, 2, j)
        p0 = torch.gather(ps, 2, j - 1)
        p1 = torch.gather(ps, 2, j)
        alpha = ((q - c0) / (c1 - c0 + 1e-8)).clamp(0.0, 1.0)
        return (1.0 - alpha) * p0 + alpha * p1

    qp = _quantiles(p, a)
    qg = _quantiles(g, b)
    per_dir = (qp - qg).abs().mean(dim=-1)  # (B,D)
    loss = per_dir.max(dim=-1).values
    valid = (bg.flatten(1).sum(dim=1) > 0).float()
    return (loss * valid).sum() / valid.sum().clamp(min=1.0)


def boundary_chamfer_loss(logits, label, k=256, spacing_yx=1.0, mode='sum',
                          tau=0.0):
    """Chamfer 距离（边界点集双向最近邻匹配，非 OT，2026-12-04）。

    与 OTBL 的区别：不做质量搬运、不施加边缘约束，只做最近邻匹配。
    d(P→G) 罚预测边界点远离 GT 边界（压假阳岛），d(G→P) 罚 GT 漏检边界。
    文献：Fan et al., CVPR 2017；Achlioptas et al., ICML 2018。
    mode: sum = d(P→G)+d(G→P)（经典 CD）；max = 两侧取最大（更贴 HD）；
          p2g / g2p = 单边消融。
    tau: 可选距离截断（归一化坐标），0 表示不截断。
    """
    p, a, g, b, bg = _boundary_points(logits, label, k=k, spacing_yx=spacing_yx)
    C = torch.cdist(p, g)
    if float(tau) > 0:
        C = C.clamp(max=float(tau))
    d_pg = (a * C.min(dim=2).values).sum(dim=1)
    d_gp = (b * C.min(dim=1).values).sum(dim=1)
    if mode == 'p2g':
        loss = d_pg
    elif mode == 'g2p':
        loss = d_gp
    elif mode == 'max':
        loss = torch.maximum(d_pg, d_gp)
    elif mode == 'sum':
        loss = d_pg + d_gp
    else:
        raise ValueError('未知 chamfer mode %r' % (mode,))
    valid = (bg.flatten(1).sum(dim=1) > 0).float()
    return (loss * valid).sum() / valid.sum().clamp(min=1.0)


def boundary_cpd_loss(logits, label, k=256, spacing_yx=1.0, sigma=0.05,
                      outlier=0.1, mode='sym'):
    """Coherent Point Drift（GMM 概率点集配准，非 OT，2026-12-04）。

    把 GT 边界点看作以预测边界点为高斯中心的 GMM 采样，最小化负对数似然：
        -log [ (1-w)·mean_m N(x|y_m, σ²I) + w·U ]
    梯度是软最近邻（后验责任）加权，不做质量搬运/边缘约束（区别于 Sinkhorn OT）。
    outlier 为均匀背景权重，避免 σ 很小时远处点把 NLL 拉爆。
    文献：Myronenko & Song, "Point Set Registration: Coherent Point Drift", TPAMI 2010。
    mode: sym = 双向平均；p2g / g2p = 单边消融。
    """
    p, a, g, b, bg = _boundary_points(logits, label, k=k, spacing_yx=spacing_yx)
    s2 = max(float(sigma) ** 2, 1e-12)
    log_peak = -math.log(2.0 * math.pi * s2)

    def _nll(src, sw, dst, dw):
        # src 为被建模点集，dst 为高斯中心；dw 为高斯分量权重
        d2 = torch.cdist(dst, src).pow(2)
        log_comp = -d2 / (2.0 * s2)
        log_w = torch.log(dw.clamp(min=1e-12)).unsqueeze(1)
        log_emp = torch.logsumexp(log_w + log_comp, dim=1) + log_peak
        log_uni = torch.full_like(log_emp, math.log(max(float(outlier), 1e-12)))
        log_in = math.log(max(1.0 - float(outlier), 1e-12))
        mix = torch.logaddexp(log_in + log_emp, log_uni)
        # 减去「完全重合」时的参考密度，使损失在 0 附近起算（只改变常数，不改梯度）
        mix = mix - (log_peak + log_in)
        return -(sw * mix).sum(dim=1) / sw.sum(dim=1).clamp(min=1e-6)

    d_pg = _nll(g, b, p, a)  # GT 点由预测点解释（漏检）
    d_gp = _nll(p, a, g, b)  # 预测点由 GT 点解释（假阳）
    if mode == 'p2g':
        loss = d_pg
    elif mode == 'g2p':
        loss = d_gp
    elif mode == 'sym':
        loss = 0.5 * (d_pg + d_gp)
    else:
        raise ValueError('未知 cpd mode %r' % (mode,))
    valid = (bg.flatten(1).sum(dim=1) > 0).float()
    return (loss * valid).sum() / valid.sum().clamp(min=1.0)


def _geodesic_from_seeds(cost, seeds):
    """从种子点出发的测地距离（skimage MCP_Geometric，2D）。

    cost 为逐像素步代价（须 > 0），邻域 8 连通；等价于 GeodisTK/FastGeodis 的
    raster-scan 测地距离（SiNGR 官方实现用的是后者，两者都是同一图上的
    「代价加权最短路径」，本机没有 C++ 编译器时用前者复现）。
    """
    from skimage.graph import MCP_Geometric
    starts = np.argwhere(seeds)
    mcp = MCP_Geometric(np.ascontiguousarray(cost, dtype=np.float64),
                        fully_connected=False)
    cum, _ = mcp.find_costs(list(map(tuple, starts)))
    return cum.astype(np.float32)


def signed_geodesic_map(label, image, margin=0.5, lamb=0.5):
    """SiNGR（MICCAI 2024）的监督目标：有符号归一化测地变换图（2D 版）。

    按官方 geodesic_map.get_SGC_distance + geodesic_transform.transform_geo_dist
    （label_name='fast_sgc_margin'）逐条复现：
      1) 种子 = GT 掩膜的 Canny 轮廓；
      2) gd   = 以「1 + λ|∇I|」为步代价的测地距离（图像感知）；
      3) gd0  = 同样子、λ=0（纯几何距离），roi = {gd0 ≤ max gd0(前景内)}；
      4) roi 外填 max_bg（roi∩背景 上 gd 的最大值），背景取负 → 有符号；
      5) 前景/背景分别按前景内最大 gd 归一，再压 margin：前景 [0.5,1]、背景 [-1,-0.5]。
    返回 (B,H,W) float32，GT 为空的样本整图为 -1（与官方 transform 一致）。
    """
    from skimage.feature import canny
    from skimage.morphology import binary_erosion

    gtn = (label.detach().cpu().numpy() > 0)
    if gtn.ndim == 4:
        gtn = gtn[:, 0]
    imgn = image.detach().cpu().numpy()
    if imgn.ndim == 4:
        imgn = imgn[:, 0]
    out = np.full(gtn.shape, -1.0, dtype=np.float32)
    for i in range(gtn.shape[0]):
        m = gtn[i]
        if not m.any():
            continue
        img = imgn[i].astype(np.float32)
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        seeds = canny(m.astype(np.float32), sigma=1.0)
        if not seeds.any():
            seeds = m & ~binary_erosion(m)
        gy, gx = np.gradient(img)
        cost = 1.0 + float(lamb) * np.hypot(gy, gx)
        gd = _geodesic_from_seeds(cost, seeds)
        gd0 = _geodesic_from_seeds(np.ones_like(cost), seeds)
        roi = gd0 <= gd0[m].max()
        s = gd.copy()
        bg = ~m
        max_bg = s[roi & bg].max() if (roi & bg).any() else 0.0
        s[~roi] = max_bg
        s[bg] = -s[bg]
        # transform_geo_dist（fast_sgc_margin）
        s[m] = np.clip(s[m], 0.0, None)
        s[bg] = np.clip(s[bg], None, 0.0)
        fg_max = float(s[m].max())
        s[bg] = np.clip(s[bg], -fg_max, None)
        s[m] = s[m] / (fg_max + 1e-8)
        s[bg] = s[bg] / (fg_max + 1e-8)
        s[m] = s[m] * (1.0 - float(margin)) + float(margin)
        s[bg] = s[bg] * (1.0 - float(margin)) - float(margin)
        out[i] = np.clip(s, -1.0, 1.0)
    return torch.from_numpy(out)


def singr_loss_parts(out, label, image, alpha=2.0, beta=1.0, margin=0.5,
                     lamb=0.5):
    """SiNGR 的 SignedFocalLoss（MICCAI 2024，官方参数 α=2、β=1、margin=0.5）。

    pred = tanh(logit)，target = signed_geodesic_map；
    w = α·|p−g|^β，同号时直接加权、异号时 clamp(min=1)（官方 use_opposite_sign）；
    L = mean(|p−g|·detach(w))。
    """
    logit = out[:, 1] - out[:, 0]
    pred = torch.tanh(logit)
    gt = signed_geodesic_map(label, image, margin=margin, lamb=lamb).to(pred.device)
    diff = (pred - gt).abs()
    unsigned = diff.pow(float(beta)) * float(alpha)
    same_sign = torch.sign(pred) * torch.sign(gt) > 0
    weight = torch.where(same_sign, unsigned,
                         torch.clamp(unsigned, min=1.0)).detach()
    loss = (diff * weight).mean()
    return loss, diff.mean()


class NuPredictor(nn.Module):
    """DNA-TLoss 的 NuPredictor（Front Med 2026）：三层 3×3 卷积 + 全局平均池化 + 两层 MLP。

    输出每张图一个正标量 ν（Softplus），控制 Student's t 的尾部厚度：
    ν 小 = 重尾（抗离群/标注噪声），ν 大 = 接近高斯（对误差更敏感）。
    论文未给隐层通道数，这里取 16（MLP 隐层按论文取 32）。
    """

    def __init__(self, in_ch=1, hid=16, mlp_hid=32):
        super(NuPredictor, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, hid, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(hid, hid, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(hid, hid, 3, 1, 1), nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(nn.Linear(hid, mlp_hid), nn.ReLU(inplace=True),
                                 nn.Linear(mlp_hid, 1))

    def forward(self, x):
        z = self.pool(self.conv(x)).flatten(1)
        # +0.1 只为避开 ν→0 的数值奇点，不改变 Softplus 的正性约束
        return F.softplus(self.mlp(z)) + 0.1


class DNATLoss(nn.Module):
    """DNA-TLoss（Norouziazad et al., Frontiers in Medicine 2026）逐项复现。

    L_s = mean_i [ -logΓ((ν+1)/2) + logΓ(ν/2) + ½log(πν) - ½λ_i
                   + ((ν+1)/2)·log(1 + e^{λ_i}(p_i-y_i)²/ν) ]
    L   = Σ_s w_s·L_s，s ∈ {1.0, 0.5, 0.25}，w = {1.0, 0.5, 0.3}

    - ν：由 NuPredictor 从输入图预测，**逐样本**，与网络一起反传；
    - λ：每个尺度一张可学习逐像素精度图（log-precision），初始化 0（单位精度）；
    - 多尺度：概率图双线性缩放、GT 最近邻缩放，各尺度独立 λ。

    与原文的两处实现差异（都会在 docs 里注明）：
      1) 原文 Eq.(3) 按像素求和，量级随分辨率（224²≈5 万）变化，直接照搬会压过
         其余损失；这里按像素取均值（对同一尺度只差常数因子，梯度方向不变）。
      2) 原文的 10⁻⁶ 常数加在 log/exp 内部，这里同样加 eps；另把 λ 截断在 ±8，
         防止 exp(λ) 溢出导致 NaN。
    """

    def __init__(self, size=224, scales=(1.0, 0.5, 0.25), weights=(1.0, 0.5, 0.3),
                 eps=1e-6):
        super(DNATLoss, self).__init__()
        self.scales = tuple(float(s) for s in scales)
        self.weights = tuple(float(w) for w in weights)
        self.eps = float(eps)
        self.nu_pred = NuPredictor(1)
        self.lams = nn.ParameterList()
        for s in self.scales:
            h = max(1, int(round(float(size) * s)))
            self.lams.append(nn.Parameter(torch.zeros(1, 1, h, h)))

    def forward(self, out, label, image):
        logit = out[:, 1] - out[:, 0]
        prob = torch.sigmoid(logit).unsqueeze(1)
        y = label.float()
        if y.dim() == 3:
            y = y.unsqueeze(1)
        elif y.dim() == 4 and y.shape[1] != 1:
            y = y[:, :1]
        nu = self.nu_pred(image).view(-1, 1, 1, 1)
        const = (-torch.lgamma((nu + 1.0) / 2.0) + torch.lgamma(nu / 2.0)
                 + 0.5 * torch.log(math.pi * nu + self.eps))
        total = 0.0
        for i, w_s in enumerate(self.weights):
            lam = self.lams[i]
            h, w = lam.shape[-2:]
            p_s = F.interpolate(prob, size=(h, w), mode='bilinear', align_corners=False)
            y_s = F.interpolate(y, size=(h, w), mode='nearest')
            lam = lam.clamp(-8.0, 8.0)
            d2 = (p_s - y_s) ** 2
            per = (const - 0.5 * lam
                   + ((nu + 1.0) / 2.0)
                   * torch.log1p(torch.exp(lam) * d2 / (nu + self.eps)))
            total = total + w_s * per.mean()
        return total, (prob - y).abs().mean()


def _sobel_grad(x):
    """单通道图的 Sobel 梯度 (gx, gy)，输入 (B,1,H,W)。"""
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
                      device=x.device).view(1, 1, 3, 3) / 8.0
    ky = kx.transpose(-1, -2)
    return F.conv2d(x, kx, padding=1), F.conv2d(x, ky, padding=1)


def boundary_iou_loss(logits, label, band=3):
    """Boundary IoU（2026-12-03）：只在 GT 边界带内计算软 IoU。

    论文：Cheng et al., CVPR 2021。把监督集中到边界带，内部大面积正确像素不稀释梯度。
    """
    prob, gt = _prob_gt_binary(logits, label)
    bg = _soft_boundary_map(gt)
    k = 2 * int(band) + 1
    band_mask = (F.max_pool2d(bg, kernel_size=k, stride=1, padding=int(band)) > 0).float()
    p = prob * band_mask
    g = gt * band_mask
    inter = (p * g).sum(dim=(1, 2, 3))
    union = (p + g - p * g).sum(dim=(1, 2, 3))
    loss = 1.0 - (inter + 1.0) / (union + 1.0)
    valid = (bg.flatten(1).sum(dim=1) > 0).float()
    return (loss * valid).sum() / valid.sum().clamp(min=1.0)


def curvature_loss(logits, label, eps=1e-6):
    """Level-set 曲率正则（2026-12-03）：罚预测边界的高曲率。

    近似 κ = div(∇u/|∇u|)，只用预测概率，不需要 GT；用于抑制锯齿与细小岛。
    参考：HDNeXt (ACCV 2024) 的曲率项、颈动脉超声的 curvature 代价项。
    """
    prob, gt = _prob_gt_binary(logits, label)
    b = _soft_boundary_map(prob)
    w = b / b.sum(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
    gx, gy = _sobel_grad(prob)
    mag = torch.sqrt(gx * gx + gy * gy + eps)
    nx, ny = gx / mag, gy / mag
    dnx, dny = _sobel_grad(nx)[0], _sobel_grad(ny)[1]
    kappa = dnx + dny
    loss = (kappa.abs() * w).sum(dim=(1, 2, 3))
    valid = (b.flatten(1).sum(dim=1) > 0).float()
    return (loss * valid).sum() / valid.sum().clamp(min=1.0)


def _fd_grad(u):
    """中心差分梯度（replicate 边界），返回与 u 同尺寸的 (gx, gy)。"""
    px = F.pad(u, (1, 1, 0, 0), mode='replicate')
    py = F.pad(u, (0, 0, 1, 1), mode='replicate')
    return (0.5 * (px[..., :, 2:] - px[..., :, :-2]),
            0.5 * (py[..., 2:, :] - py[..., :-2, :]))


def _fd_div(vx, vy):
    """向量场 (vx, vy) 的散度，与 _fd_grad 用同一套中心差分。"""
    gx, _ = _fd_grad(vx)
    _, gy = _fd_grad(vy)
    return gx + gy


def hdnext_lcr_parts(out, image, sigma=3.0, lam1=1.0, lam2=1.0, eps=1e-3):
    """HDNeXt（ACCV 2024, LNCS 15478）L_CR 的曲率项与区域拟合项。

    原文 Eq.(7) 的能量泛函：min_u ∫ ψ(κ)|∇u|dx + μ·D(u, f)，其中 u 是水平集函数、
    κ 是水平集曲线的曲率；R(·) 选 TSC（total squared curvature，Langer & Singer），
    D(u, f) 选 RSF（Region-Scalable Fitting，Li et al. 2008）。原文 Eq.(8) 给出的是
    该泛函的一阶最优性条件（ADMM + 增广拉格朗日）的残差形式，作者在仓库 README 里写
    "Curvature-Region Loss ... one simple implementation version"，但公开仓库没有放出
    损失代码，正文也没有给 μ、β、α、η、λ_i 的取值。因此这里按 Eq.(7) 的**能量形式**
    直接实现（与残差形式极小化同一个泛函，且不需要引入未公开的乘子/步长），网络输出
    的软掩膜作为水平集函数 u、原图作为 f：

      曲率项  L_Curve = Σ(κ²·|∇u|) / Σ|∇u|，κ = div(∇u / |∇u|)
              —— |∇u| 加权的平均平方曲率（TSC 的归一化离散形式，无量纲、与目标尺寸无关）
      数据项  L_Data  = Σ[δ(φ)·(λ1·e1 − λ2·e2)] / Σδ(φ)，φ = 0.5 − u，δ 为标准正则化
              Dirac（ε=1）；f1 = Kσ*(H·f)/(Kσ*H)、f2 = Kσ*((1−H)·f)/(Kσ*(1−H)) 为
              局部内外均值，e1 = Kσ*(f−f1)²、e2 = Kσ*(f−f2)²（σ=3 为 RSF 默认核宽）。
              δ(φ) 把数据项限制在轮廓上，对应 Eq.(8) 的 μδ(φ)[−λ1e1+λ2e2]。

    与原文的差异（必须标注）：① 原文用 ADMM 残差平方 + 未公开的 μ/β/α/η/λ_i，这里按
    Eq.(8) 的 δ(φ) 数据项 + Eq.(7) 的 TSC 曲率项直接组合（同一泛函，数值更稳）；
    ② 曲率项做了 |∇u| 归一化，避免 224² 像素尺度下曲率量级（~1/R²）把该项压成背景噪声；
    ③ RSF 的 ν(|∇f1|²+|∇f2|²) 平滑项未加（Eq.(8) 的残差里也没有它）。
    返回 (l_curve, l_data)，两个标量都按 batch 平均，权重由调用方（--hd_w 等）给。
    """
    prob = torch.softmax(out, dim=1)[:, 1:2]
    img = image.mean(dim=1, keepdim=True) if image.shape[1] > 1 else image
    if img.shape[-2:] != prob.shape[-2:]:
        img = F.interpolate(img, size=prob.shape[-2:], mode='bilinear', align_corners=False)

    # 曲率项：先 3×3 均值平滑（replicate 边界；avg_pool 的零填充会造出假边界），
    # 抑制单像素噪声把 (0/0) 放大成假曲率
    k3 = torch.ones(1, 1, 3, 3, dtype=prob.dtype, device=prob.device) / 9.0
    u = F.conv2d(F.pad(prob, (1, 1, 1, 1), mode='replicate'), k3)
    gx, gy = _fd_grad(u)
    gmag = torch.sqrt(gx * gx + gy * gy + eps * eps)
    nx, ny = gx / gmag, gy / gmag
    kappa = _fd_div(nx, ny)
    l_curve = ((kappa * kappa * gmag).flatten(1).sum(dim=1)
               / (gmag.flatten(1).sum(dim=1) + 1e-8)).mean()

    # 区域拟合项：高斯核 Kσ 下的局部内外均值与拟合误差
    rad = max(1, int(round(3.0 * float(sigma))))
    coord = torch.arange(-rad, rad + 1, dtype=prob.dtype, device=prob.device)
    k1 = torch.exp(-(coord * coord) / (2.0 * float(sigma) ** 2))
    k1 = k1 / k1.sum()
    ker = (k1[:, None] * k1[None, :])[None, None]

    def _blur(x):
        return F.conv2d(F.pad(x, (rad, rad, rad, rad), mode='replicate'), ker)

    # RSF 的局部拟合误差在核中心 x 处取值：
    #   e(x) = Kσ*(f−f_c)² = Kσ*(f²) − 2·f_c·(Kσ*f) + f_c²·(Kσ*1)
    # 不能先对 f_c 做模糊（那是把空间变化的 f_c 混进核内，能量方向会反）。
    Kf = _blur(img)
    Kf2 = _blur(img * img)
    K1 = _blur(torch.ones_like(img))
    H = prob
    f1 = _blur(H * img) / (_blur(H) + 1e-6)
    f2 = _blur((1.0 - H) * img) / (_blur(1.0 - H) + 1e-6)
    e1 = (Kf2 - 2.0 * f1 * Kf + f1 * f1 * K1).clamp_min(0.0)
    e2 = (Kf2 - 2.0 * f2 * Kf + f2 * f2 * K1).clamp_min(0.0)
    # 数据项按 Eq.(8) 的 δ(φ) 形式取在零水平集上。离散上用 coarea 公式
    # δ(φ)|∇φ|dx = 轮廓测度，故以 |∇u| 作权重（等价于在最陡的边界带上取平均），
    # 避免 ε 取 1 时 δ(0.5−u) 在整个 [0.05,0.95] 上几乎恒定、数据项退化成全图平均。
    # 若写成整域 λ1e1H+λ2e2(1−H)，边界带两侧会被重复计权，能量反而不在真边界取极小；
    # 逐像素的区域竞争力 (e1−e2) 只在轮廓上作用，才是原文 Eq.(8) 的机制。
    l_data = ((gmag * (lam1 * e1 - lam2 * e2)).flatten(1).sum(dim=1)
              / (gmag.flatten(1).sum(dim=1) + 1e-8)).mean()
    return l_curve, l_data


def normal_consistency_loss(logits, label, eps=1e-6):
    """边界法向一致性（2026-12-03）：在 GT 边界上对齐预测/GT 的边界法向。"""
    prob, gt = _prob_gt_binary(logits, label)
    bg = _soft_boundary_map(gt)
    gx, gy = _sobel_grad(gt)
    mg = torch.sqrt(gx * gx + gy * gy + eps)
    ngx, ngy = gx / mg, gy / mg
    px, py = _sobel_grad(prob)
    mp = torch.sqrt(px * px + py * py + eps)
    npx, npy = px / mp, py / mp
    cos = (npx * ngx + npy * ngy).abs()
    w = bg / bg.sum(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
    loss = ((1.0 - cos) * w).sum(dim=(1, 2, 3))
    valid = (bg.flatten(1).sum(dim=1) > 0).float()
    return (loss * valid).sum() / valid.sum().clamp(min=1.0)


def star_polar_loss(logits, label, rays=72, samples=64, temp=20.0):
    """星凸/极坐标径向损失（2026-12-03）。

    以 GT 质心为极点，沿 72 条射线采样边界响应，用 soft-argmax 求预测与 GT 的
    边界半径 r(θ)，罚 |r_pred−r_gt|。颈动脉近似星凸；该损失约束单闭合轮廓。
    """
    prob, gt = _prob_gt_binary(logits, label)
    b, _, h, w = prob.shape
    dev = prob.device
    ys = torch.arange(h, device=dev, dtype=prob.dtype).view(1, h, 1)
    xs = torch.arange(w, device=dev, dtype=prob.dtype).view(1, 1, w)
    denom = gt.sum(dim=(1, 2, 3)).clamp(min=1.0)
    cy = (gt * ys).sum(dim=(1, 2, 3)) / denom   # (B,)
    cx = (gt * xs).sum(dim=(1, 2, 3)) / denom
    rmax = 0.5 * math.sqrt(float(h * h + w * w))
    ang = torch.linspace(0.0, 2.0 * math.pi, int(rays) + 1, device=dev)[:-1]
    rr = torch.linspace(0.0, 1.0, int(samples), device=dev)  # 归一化半径
    px = cx.view(-1, 1, 1) + rr.view(1, 1, -1) * rmax * torch.cos(ang).view(1, -1, 1)
    py = cy.view(-1, 1, 1) + rr.view(1, 1, -1) * rmax * torch.sin(ang).view(1, -1, 1)
    gx_n = 2.0 * (px + 0.5) / float(w) - 1.0
    gy_n = 2.0 * (py + 0.5) / float(h) - 1.0
    grid = torch.stack([gx_n, gy_n], dim=-1)  # (B,rays,samples,2)

    def _radius(m):
        bm = _soft_boundary_map(m)
        s = F.grid_sample(bm, grid, mode='bilinear', align_corners=False).squeeze(1)
        a = torch.softmax(s * float(temp), dim=-1)
        return (a * rr.view(1, 1, -1)).sum(dim=-1)  # (B,rays)

    rp = _radius(prob)
    rg = _radius(gt)
    loss = (rp - rg).abs().mean(dim=-1)
    valid = (gt.flatten(1).sum(dim=1) > 0).float()
    return (loss * valid).sum() / valid.sum().clamp(min=1.0)


def star_convex_projection_loss(logits, label, rays=72, samples=64,
                                temp=20.0, tau=0.1):
    """星凸投影损失（2026-12-04）。

    先用 soft-argmax 求预测的径向 profile r(θ)，再把每个像素按 (r,θ) 判定是否落在
    星凸包内，惩罚包外的预测概率。等价于可微的星凸约束，用于压掉射线外的孤立岛。
    这是论文径向头的简化版：不做多边形组装，只做形状约束。
    """
    prob, gt = _prob_gt_binary(logits, label)
    b, _, h, w = prob.shape
    dev = prob.device
    ys = torch.arange(h, device=dev, dtype=prob.dtype).view(1, h, 1)
    xs = torch.arange(w, device=dev, dtype=prob.dtype).view(1, 1, w)
    denom = gt.sum(dim=(1, 2, 3)).clamp(min=1.0)
    cy = (gt * ys).sum(dim=(1, 2, 3)) / denom
    cx = (gt * xs).sum(dim=(1, 2, 3)) / denom
    rmax = 0.5 * math.sqrt(float(h * h + w * w))

    ang = torch.linspace(0.0, 2.0 * math.pi, int(rays) + 1, device=dev)[:-1]
    rr = torch.linspace(0.0, 1.0, int(samples), device=dev)
    px = cx.view(-1, 1, 1) + rr.view(1, 1, -1) * rmax * torch.cos(ang).view(1, -1, 1)
    py = cy.view(-1, 1, 1) + rr.view(1, 1, -1) * rmax * torch.sin(ang).view(1, -1, 1)
    grid = torch.stack([2.0 * (px + 0.5) / float(w) - 1.0,
                        2.0 * (py + 0.5) / float(h) - 1.0], dim=-1)
    bm = _soft_boundary_map(prob)
    s = F.grid_sample(bm, grid, mode='bilinear', align_corners=False).squeeze(1)
    rp = (torch.softmax(s * float(temp), dim=-1) * rr.view(1, 1, -1)).sum(dim=-1)

    dy = ys - cy.view(-1, 1, 1)
    dx = xs - cx.view(-1, 1, 1)
    rad = torch.sqrt(dx * dx + dy * dy + 1e-6) / rmax
    theta = torch.remainder(torch.atan2(dy, dx), 2.0 * math.pi)
    idx = theta / (2.0 * math.pi) * float(rays)
    i0 = torch.floor(idx).long() % int(rays)
    frac = idx - torch.floor(idx)
    i1 = (i0 + 1) % int(rays)
    flat0 = i0.reshape(b, -1)
    flat1 = i1.reshape(b, -1)
    g0 = rp.gather(1, flat0).reshape(b, 1, h, w)
    g1 = rp.gather(1, flat1).reshape(b, 1, h, w)
    r_theta = (1.0 - frac) * g0 + frac * g1
    mask = torch.sigmoid((r_theta - rad) / float(tau))
    p = prob
    loss = (p * (1.0 - mask)).sum(dim=(1, 2, 3)) / p.sum(dim=(1, 2, 3)).clamp(min=1.0)
    valid = (gt.flatten(1).sum(dim=1) > 0).float()
    return (loss * valid).sum() / valid.sum().clamp(min=1.0)



def boundary_topk_hd_loss(logits, label, k=256, hd_k=16, tau=16.0,
                          spacing_yx=1.0, term='sym'):
    """边界点集上的有界 top-k HD（2026-12-02，OTBL 缺失的 HD 项）。

    与 RHD 的区别：只在预测/GT 的边界点上取距离，不再对所有前景像素做质量归一；
    与 OTBL 的区别：OT 项匹配均值，这里固定取最远 hd_k 个边界点，专门压 HD 尾部。
    """
    prob, gt = _prob_gt_binary(logits, label)
    bp = _soft_boundary_map(prob)
    bg = _soft_boundary_map(gt)
    b, _, h, w = prob.shape
    kk = min(int(k), h * w)
    _, ip = torch.topk(bp.flatten(1), kk, dim=1)
    _, ig = torch.topk(bg.flatten(1), kk, dim=1)

    ys = torch.arange(h, device=prob.device, dtype=prob.dtype) * float(spacing_yx)
    xs = torch.arange(w, device=prob.device, dtype=prob.dtype)
    yy = ys.view(1, h, 1).expand(b, h, w).reshape(b, -1)
    xx = xs.view(1, 1, w).expand(b, h, w).reshape(b, -1)
    coords = torch.stack([yy, xx], dim=-1)
    P = torch.gather(coords, 1, ip.unsqueeze(-1).expand(-1, -1, 2))
    G = torch.gather(coords, 1, ig.unsqueeze(-1).expand(-1, -1, 2))

    D = torch.cdist(P, G)
    d_pg = D.min(dim=2).values
    d_gp = D.min(dim=1).values
    kd = min(int(hd_k), kk)
    fp = torch.topk(d_pg, kd, dim=1).values.mean(dim=1)
    fn = torch.topk(d_gp, kd, dim=1).values.mean(dim=1)
    per = 0.5 * (fp + fn) if term == 'sym' else torch.maximum(fp, fn)
    per = torch.clamp(per / max(float(tau), 1e-6), max=1.0)
    valid = ((gt.flatten(1).sum(dim=1) > 0) &
             (bp.flatten(1).sum(dim=1) > 0)).float()
    return (per * valid).sum() / valid.sum().clamp(min=1.0)


def connectivity_aware_loss(logits, label, tau=8.0, spacing_yx=1.0):
    """连通域/孤立岛惩罚（CAHL，2026-12-02）。

    对预测做阈值化并取最大连通域，罚远离该主连通域的前景概率；梯度只经 prob 回传。
    目标：HD 的 max 尾部常由远离主体的孤立假阳岛主导，这一项与距离/边界损失正交。
    """
    from scipy.ndimage import label as nd_label, distance_transform_edt
    prob, gt = _prob_gt_binary(logits, label)
    b = prob.shape[0]
    vals = []
    for i in range(b):
        if float(gt[i].sum()) <= 0.0:
            vals.append(prob.new_zeros(()))
            continue
        pred = (prob[i, 0].detach().cpu().numpy() > 0.5)
        if pred.sum() == 0:
            vals.append(prob.new_zeros(()))
            continue
        lab, n = nd_label(pred)
        if n <= 1:
            vals.append(prob.new_zeros(()))
            continue
        counts = np.bincount(lab.ravel())
        counts[0] = 0
        main = lab == int(counts.argmax())
        d = distance_transform_edt(~main, sampling=(float(spacing_yx), 1.0))
        d = torch.from_numpy(d).to(device=prob.device, dtype=prob.dtype)
        pen = prob[i, 0] * torch.clamp(d - float(tau), min=0.0)
        vals.append(pen.mean() / max(float(tau), 1e-6))
    return torch.stack(vals).mean()


def surface_dice_loss(logits, label, tau=4.0, spacing_yx=1.0):
    """容差带表面 Dice 损失（2026-12-02）：1 - SurfaceDice(tau)。

    只保留边界带到边界带的命中，不惩罚内部/远处；与 HD95 的口径接近。
    """
    from scipy.ndimage import distance_transform_edt
    prob, gt = _prob_gt_binary(logits, label)
    bp = _soft_boundary_map(prob)
    bg = _soft_boundary_map(gt)
    b = prob.shape[0]
    vals = []
    for i in range(b):
        if float(gt[i].sum()) <= 0.0:
            vals.append(prob.new_zeros(()))
            continue
        g = (bg[i, 0].detach().cpu().numpy() > 0.5)
        p = (bp[i, 0].detach().cpu().numpy() > 0.5)
        if p.sum() == 0:
            vals.append(prob.new_ones(()))
            continue
        dg = distance_transform_edt(~g, sampling=(float(spacing_yx), 1.0))
        dp = distance_transform_edt(~p, sampling=(float(spacing_yx), 1.0))
        dg = torch.from_numpy(dg).to(device=prob.device, dtype=prob.dtype)
        dp = torch.from_numpy(dp).to(device=prob.device, dtype=prob.dtype)
        hit_p = (bp[i, 0] * (dg <= float(tau)).float()).sum()
        hit_g = (bg[i, 0] * (dp <= float(tau)).float()).sum()
        denom = bp[i, 0].sum() + bg[i, 0].sum()
        vals.append(1.0 - (hit_p + hit_g) / denom.clamp(min=1e-6))
    return torch.stack(vals).mean()


def regional_hd_loss(logits, label, term='sym', iters=6, alpha=150.0, eps=1e-6,
                     gate_map=None, gate_gamma=0.0, profile='mean', p=4.0,
                     topk=64, topk_tau=0.5, topk_scale=16.0,
                     topk_shape='linear', topk_cap=32.0, spacing_yx=1.0,
                     return_per=False):
    """区域 Hausdorff 距离损失（#82，Guzzi et al., MLMI 2025）的 2D 实现。

    fp = <d+(G)>_{y}  ：预测前景里、离 GT 前景多远（extra 侧）
    fn = <d+(y)>_{G}  ：GT 前景里、离预测前景多远（miss 侧）
    两者都按自身质量归一（论文 norm=0），消除面积偏置。

    term:
      sym = 0.5*(fp+fn)                  论文主用的 LAHsymLoss
      ah  = max(fp, fn)                  论文 LAHLoss（逐样本精确最大值）
      h   = max(smax(fp), smax(fn))      论文 LHLoss，smax 为 alpha 的 LogSumExp

    profile（2026-11-28 新增，默认 mean = 论文口径，逐位不变）：
      mean = 质量加权的**算术均值**距离（px）。分母是整侧前景质量，绝大多数像素
              落在 GT 内部/贴边（距离 0~1），最坏一处只分到 1/N 的权重 → 对 HD 尾部不敏感。
      tail = 尾部加权均值：r = d/I ∈ [0,1]，
              fp = ( Σ_{误差区} w·r^p / Σ_{误差区} w )^(1/p)，误差区 = {r>0}（GT 内部不参与）。
              值域仍是 [0,1]（相对窗口半径的份额），p=1 即「误差区上的平均距离份额」，
              p 越大越接近「最远那一批误差离边界多远」；对远处误差的增长是超线性的
              （128 个 1 px 贴边误差外加 20 个 12 px 误差时，读数比 mean 高约 3 倍），
              且远端像素的 per-pixel 梯度相对贴边像素被放大 (r_far/r_near)^(p-1)。
              代价：不再是 px 单位，权重需按份额重新定（0.1~0.3 与旧 0.5 的份额相当）。
              注：单个孤立远端像素仍会被误差区的像素个数摊薄，这是「按质量归一」家族的
              共性，不是实现问题。要单点主导须走 profile='topk'（固定分母 k）。
              **勘误（2026-11-30）**：此前此处写「term=h/ah 那类 max 口径已各有负结果」，
              该论断不成立——term=h 的 alpha 默认 150，而剖面值域只有 [0, I]（I≤6），
              exp(v/150)≈1+v/150 使 LogSumExp 在数值上退化为算术均值（实测 I=2 时
              相对偏差 1.2e-3、I=6 时 3.4e-3）；term=ah 是「两个均值取最大」，仍是均值。
              故 sym/ah/h 三档**全部**是带 1/N 稀释的均值型聚合，没有一个真正测过尾部。
    topk（2026-11-30 新增）：见 `_rhd_topk`，两侧各取最远 k 个、分母固定为 k。
    空前景样本按有效样本数归一后置 0，避免 bs 内个别空切片污染与 NaN。
    """
    prob = torch.softmax(logits, dim=1)[:, 1:2]
    gt = (label > 0).float()
    if gt.dim() == 3:
        gt = gt.unsqueeze(1)

    if profile == 'topk':
        return _rhd_topk(prob, gt, term=term, k=int(topk), tau=float(topk_tau),
                         scale=float(topk_scale), eps=eps,
                         shape=str(topk_shape), cap=float(topk_cap),
                         spacing_yx=float(spacing_yx), return_per=return_per)

    with torch.no_grad():
        dm_gt = positive_distance_map_2d(gt, iters)
    dm_hat = positive_distance_map_2d(prob, iters)

    axes = (1, 2, 3)
    if gate_map is None:
        pw = prob
        gw = gt
    else:
        # 门控加权版（2026-11-25）：权重 w = 1 + gamma·gate_map，只在「高频证据强且门信任」
        # 的位置追问距离误差。两侧仍按自身加权质量归一，保持与无门版同量级。
        if gate_map.shape[-2:] != prob.shape[-2:]:
            gate_map = F.interpolate(gate_map, size=prob.shape[-2:],
                                     mode='bilinear', align_corners=False)
        wgt = 1.0 + float(gate_gamma) * gate_map.clamp(min=0.0)
        pw = prob * wgt
        gw = gt * wgt

    if profile == 'mean':
        fp = (dm_gt * pw).sum(dim=axes) / (pw.sum(dim=axes) + eps)
        fn = (dm_hat * gw).sum(dim=axes) / (gw.sum(dim=axes) + eps)
    elif profile == 'tail':
        # 尾部加权：只在「有距离的像素」（误差区）上归一，GT 内部 r=0 的像素不参与稀释；
        # 再取 p 次根，值域仍为 [0,1]（相对窗口半径），p=1 即「误差区上的平均距离份额」。
        scale = float(max(1, int(iters)))
        r_gt = (dm_gt / scale).clamp(0.0, 1.0)
        r_hat = (dm_hat / scale).clamp(0.0, 1.0)
        m_gt = (r_gt > 0).float()
        m_hat = (r_hat > 0).detach().float()   # 预测侧的误差区指标牌 detach，梯度只走 r^p 的分子
        fp = (((r_gt.pow(p) * pw).sum(dim=axes)
               / ((m_gt * pw).sum(dim=axes) + eps)).clamp(min=0.0).pow(1.0 / float(p)))
        fn = (((r_hat.pow(p) * gw).sum(dim=axes)
               / ((m_hat * gw).sum(dim=axes) + eps)).clamp(min=0.0).pow(1.0 / float(p)))
    else:
        raise ValueError('rhd profile 必须是 mean / tail，收到 %r' % (profile,))
    if term == 'sym':
        per = 0.5 * (fp + fn)
    elif term == 'ah':
        per = torch.maximum(fp, fn)
    elif term == 'h':
        # 官方 logsum: alpha * log(sum(exp(x/alpha)))，按空间求和后取两侧较大者。
        # 减去 alpha*log(N)：直接使用时该式含常数项 alpha*log(N)（224² 约 1624），
        # 会把 0.5CE+0.5Dice（约 0.6）完全淹没，无法等权相加；减去常数后是标准
        # soft-max（≈ 剖面内最大距离，上界为 iters），与 sym/ah 同量级、可加。
        n_pix = float(dm_gt[0].numel())
        offset = alpha * math.log(n_pix)
        fp_l = alpha * torch.log(torch.sum(torch.exp((dm_gt * prob) / alpha), dim=axes) + eps) - offset
        fn_l = alpha * torch.log(torch.sum(torch.exp((dm_hat * gt) / alpha), dim=axes) + eps) - offset
        per = torch.maximum(fp_l, fn_l)
    else:
        raise ValueError('rhd term 必须是 sym / ah / h，收到 %r' % (term,))

    valid = (gt.sum(dim=axes) > 0).float()
    if return_per:
        return per * valid
    return (per * valid).sum() / valid.sum().clamp(min=1.0)


def boundary_soft_ce(logits, label, eps=0.25, radius=1):
    """边界带软标签 CE：GT 边界带 ±radius 像素内的目标向 0.5 软化。

    前景像素目标由 (1,0) 变为 (1-eps, eps)，背景像素由 (0,1) 变为 (eps, 1-eps)，
    eps ∈ [0, 0.5]；eps=0.5 时带内目标恒为 (0.5, 0.5)。

    动机（docs/low-score-samples.md §5）：低分误差集中在贴 GT 的 1 px 边界带，
    该带梯度仅为全图均值的 1.9 倍，属标注歧义区。继续用硬标签逼模型贴合等于
    放大标签噪声，故降低带内监督强度，把容量让给可学的内部与远端区域。

    eps=0 时严格退化为普通交叉熵（冒烟脚本用该恒等性做校验）。
    """
    fg = (label > 0).float().unsqueeze(1)
    dil = F.max_pool2d(fg, kernel_size=3, stride=1, padding=1)
    ero = 1.0 - F.max_pool2d(1.0 - fg, kernel_size=3, stride=1, padding=1)
    band = (dil - ero).clamp(0.0, 1.0)
    for _ in range(int(radius) - 1):
        band = F.max_pool2d(band, kernel_size=3, stride=1, padding=1)
    soft = fg * (1.0 - eps) + (1.0 - fg) * eps
    p_fg = torch.where(band > 0, soft, fg)
    target = torch.cat([1.0 - p_fg, p_fg], dim=1)
    logp = F.log_softmax(logits, dim=1)
    return -(target * logp).sum(dim=1).mean()


class BoundaryLoss(nn.Module):
    """Boundary Loss（Kervadec et al., MIDL 2019）：用 GT 有符号距离图给预测概率加权。

    只依赖 GT 几何、不假设图像边界锐利，与本项目的数据实测前提一致；
    与 Dice 互补，用于检验「显式边界项」是否等价于本文的边界带加权 CE。
    """

    def forward(self, logits, label):
        import numpy as np

        prob = torch.softmax(logits, dim=1)[:, 1]
        gt = (label > 0).detach().cpu().numpy()
        phi = torch.from_numpy(np.stack([_signed_distance(g) for g in gt]))
        return (prob * phi.to(prob.device).float()).mean()


def common_support_mask(prob, gt, thr=0.5):
    """Marzola et al. (IEEE IUS 2023) 的公共支撑掩膜 M（原文 §III-B 式(3)）。

    M 只在「GT 与预测在该列都至少有一个前景像素」的列为 1，其余为 0。
    预测用硬阈值 prob > thr 二值化；掩膜本身 detach，只作加权、不回传梯度。
    返回 (B,H,W) 的 0/1 浮点张量，可直接与逐像素 prob/gt 相乘。
    """
    if gt.dim() == 4:
        gt = gt[:, 0]
    with torch.no_grad():
        gt_col = (gt > 0.5).any(dim=1)              # (B,W)
        pr_col = (prob > float(thr)).any(dim=1)     # (B,W)
        m = (gt_col & pr_col).float()
    return m[:, None, :].expand(-1, gt.shape[1], -1)


def generalized_dice_loss(prob, gt, mask=None, eps=1e-12):
    """Generalized Dice（Marzola 式(1)–(2)）：逐类权重 w_k = 1 / (Σ_i T_ki)^2。

    与常规 GDL 的两处一致化：
      · 类权重按**整个 batch** 的前景/背景像素总数计算（原文：per batch）；
      · mask 不为空时先对 T 与 P 同时乘 M，再做同一算式（原文 CDL 式(3)）。
    输入 prob/gt 为 (B,H,W)（gt 的 (B,1,H,W) 会自动 squeeze），返回标量。
    """
    if gt.dim() == 4:
        gt = gt[:, 0]
    if mask is not None:
        prob = prob * mask
        gt = gt * mask
    t1, p1 = gt, prob
    t0, p0 = 1.0 - gt, 1.0 - prob
    t_sum = torch.stack([t0.sum(), t1.sum()])
    p_sum = torch.stack([p0.sum(), p1.sum()])
    inter = torch.stack([(t0 * p0).sum(), (t1 * p1).sum()])
    w = 1.0 / (t_sum * t_sum + eps)
    return 1.0 - 2.0 * (w * inter).sum() / ((w * (t_sum + p_sum)).sum() + eps)


def boundary_loss_common_support(prob, gt, mask=None):
    """公共支撑 Kervadec 边界项（Marzola 式(4)，参考文献 [17]）。

    L_B = mean(s_p · φ_G(p))，φ_G 为 GT 有符号距离（内部为负、外部为正），
    再按公共支撑 M 逐像素加权。原文式(4) 的 PDF 抽取残缺（同时提到 Φ_G 与 Φ_P），
    这里采用 [17] Kervadec 原式的 Φ_G 版本，并把 M 作用到被积函数上；
    距离图沿用项目 BoundaryLoss 的归一化口径（按边长归一化到 ~[-0.5,0.5]）。

    注意：Kervadec 项在正确预测时取负值。Marzola 的动态权重按「各项值占总损失的
    份额 = P_i」反解权重（w_i = P_i·Tot/L_i），负损失会让权重变负、优化方向反转。
    因此这里减去它的理论下界 mean(min(φ_G,0)·M)（只依赖 GT，是常数平移），
    使三项都非负；梯度逐元素不变，最小点（完美预测）对应 0。
    """
    import numpy as np

    gt_np = (gt.detach().cpu().numpy() > 0.5)
    phi = torch.from_numpy(
        np.stack([_signed_distance(g) for g in gt_np])
    ).to(prob.device).float()
    val = prob * phi
    if mask is not None:
        val = val * mask
    # 下界：仅在 φ<0（GT 内部）时取 φ，再乘同一个 M
    base = torch.minimum(phi, torch.zeros_like(phi))
    if mask is not None:
        base = base * mask
    return val.mean() - base.mean()


def marzola_loss_parts(logits, label, weights=(1.0, 1.0, 1.0)):
    """Marzola et al. (IEEE IUS 2023) 三项损失：GDL / CDL / 公共支撑边界项。

    返回 (total, l_gdl, l_cdl, l_bl)。total = Σ w_i · L_i，权重由调用方按
    原文「epoch 开始时按当前损失值调整」的规则给出（见 trainer 的 marzola 分支）。

    与原文的两处工程约束：
      1. 若整批的公共支撑 M 为空（预测完全无前景），CDL/BL 会变成零梯度死锁，
         此时退化为不加掩膜的 GDL/BL，保证训练能继续；原文未讨论该边界情况。
      2. 原文伪代码写作 w_i = L_i · Tot · P_i，与正文「各项占总损失的相对份额 = P_i」
         互相矛盾（量纲也不成立）。这里按正文实现：w_i = P_i · Tot / L_i，
         使 w_i·L_i / total = P_i 精确成立。
    """
    prob = torch.softmax(logits, dim=1)[:, 1]
    gt = (label > 0).float()
    if gt.dim() == 4:
        gt = gt[:, 0]
    m = common_support_mask(prob, gt)
    l_gdl = generalized_dice_loss(prob, gt)
    if bool((m.sum() <= 0).item()):
        l_cdl = l_gdl
        l_bl = boundary_loss_common_support(prob, gt)
    else:
        l_cdl = generalized_dice_loss(prob, gt, mask=m)
        l_bl = boundary_loss_common_support(prob, gt, mask=m)
    w_gdl, w_cdl, w_bl = weights
    total = w_gdl * l_gdl + w_cdl * l_cdl + w_bl * l_bl
    return total, l_gdl, l_cdl, l_bl


class SampleWeightedCEDice(nn.Module):
    """样本级加权 0.5·CE + 0.5·Dice（按切片给权重，不是按像素）。

    与基线 [DiceLoss] 的唯一差别是聚合方式：基线在整 batch 上做全局求和，
    样本权重无法作用；这里先算每个样本的 CE / Dice，再按 w 加权平均。
    w 在 batch 内除以自身均值（保持平均权重 1），避免全难样本的 batch
    把有效学习率放大；w 全为 1 时与 0.5·CE + 0.5·DiceLoss(n_classes) 数值一致。
    """

    def __init__(self, n_classes=2):
        super(SampleWeightedCEDice, self).__init__()
        self.n_classes = n_classes

    def forward(self, logits, label, weight=None):
        label = label.long()
        if label.dim() == 4:
            label = label[:, 0]
        ce = F.cross_entropy(logits, label, reduction='none').mean(dim=(1, 2))

        prob = torch.softmax(logits, dim=1)
        tgt = torch.stack([(label == i).float() for i in range(self.n_classes)], dim=1)
        inter = (prob * tgt).sum(dim=(2, 3))
        # 分母口径必须与 DiceLoss 一致：soft 概率平方和 + 目标平方和（不是概率和）
        denom = (prob * prob).sum(dim=(2, 3)) + (tgt * tgt).sum(dim=(2, 3))
        dice = 1.0 - (2.0 * inter + 1e-5) / (denom + 1e-5)      # (B, C)
        dice = dice.mean(dim=1)                                  # 与 DiceLoss 一致：两类取平均

        if weight is None:
            w = torch.ones_like(ce)
        else:
            w = weight.to(ce.device).float().reshape(-1)
        w = w / w.mean().clamp_min(1e-6)
        loss_ce = (w * ce).sum() / w.sum()
        loss_dice = (w * dice).sum() / w.sum()
        return 0.5 * loss_ce + 0.5 * loss_dice, loss_ce


class DiceLoss(nn.Module):
    def __init__(self, n_classes):
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i  # * torch.ones_like(input_tensor)
            tensor_list.append(temp_prob.unsqueeze(1))
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _dice_loss(self, score, target):
        target = target.float()
        smooth = 1e-5
        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss

    def forward(self, inputs, target, weight=None, softmax=False):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1] * self.n_classes
        assert inputs.size() == target.size(), 'predict {} & target {} shape do not match'.format(inputs.size(), target.size())
        class_wise_dice = []
        loss = 0.0
        for i in range(0, self.n_classes):
            dice = self._dice_loss(inputs[:, i], target[:, i])
            class_wise_dice.append(1.0 - dice.item())
            loss += dice * weight[i]
        return loss / self.n_classes


def calculate_metric_percase(pred, gt):
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    if pred.sum() > 0 and gt.sum()>0:
        dice = metric.binary.dc(pred, gt)
        hd95 = metric.binary.hd95(pred, gt)
        return dice, hd95
    elif pred.sum() > 0 and gt.sum()==0:
        return 1, 0
    else:
        return 0, 0


def test_single_volume(image, label, net, classes, patch_size=[256, 256], test_save_path=None, case=None, z_spacing=1):
    image, label = image.squeeze(0).cpu().detach().numpy(), label.squeeze(0).cpu().detach().numpy()
    if len(image.shape) == 3:
        prediction = np.zeros_like(label)
        for ind in range(image.shape[0]):
            slice = image[ind, :, :]
            x, y = slice.shape[0], slice.shape[1]
            if x != patch_size[0] or y != patch_size[1]:
                slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=3)  # previous using 0
            input = torch.from_numpy(slice).unsqueeze(0).unsqueeze(0).float().cuda()
            net.eval()
            with torch.no_grad():
                outputs = net(input)
                out = torch.argmax(torch.softmax(outputs, dim=1), dim=1).squeeze(0)
                out = out.cpu().detach().numpy()
                if x != patch_size[0] or y != patch_size[1]:
                    pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
                else:
                    pred = out
                prediction[ind] = pred
    else:
        input = torch.from_numpy(image).unsqueeze(
            0).unsqueeze(0).float().cuda()
        net.eval()
        with torch.no_grad():
            out = torch.argmax(torch.softmax(net(input), dim=1), dim=1).squeeze(0)
            prediction = out.cpu().detach().numpy()
    metric_list = []
    for i in range(1, classes):
        metric_list.append(calculate_metric_percase(prediction == i, label == i))

    if test_save_path is not None:
        img_itk = sitk.GetImageFromArray(image.astype(np.float32))
        prd_itk = sitk.GetImageFromArray(prediction.astype(np.float32))
        lab_itk = sitk.GetImageFromArray(label.astype(np.float32))
        img_itk.SetSpacing((1, 1, z_spacing))
        prd_itk.SetSpacing((1, 1, z_spacing))
        lab_itk.SetSpacing((1, 1, z_spacing))
        sitk.WriteImage(prd_itk, test_save_path + '/'+case + "_pred.nii.gz")
        sitk.WriteImage(img_itk, test_save_path + '/'+ case + "_img.nii.gz")
        sitk.WriteImage(lab_itk, test_save_path + '/'+ case + "_gt.nii.gz")
    return metric_list

# ---------------------------------------------------------------------------
# 2026-11-27 新增两条「非贴边像素」损失（R50+DecoderCup 上的筛选批）
#   背景：距离图/边界带加权一族（RHD sym/ah/h、cvartail、DL、Kervadec Boundary）
#   在 R50+DecoderCup 上幅度都在门槛以下，且与 DDBE(lapf) 叠加互覆（中南
#   91.65/0.132/0.57 对 DDBE 单挂 92.009/0.12565/0.5471）。要让损失与 DDBE
#   可加，必须换到另一个统计量上：全局形状（本文件 moment_shape_loss）或
#   容差带内的表面重合（band_dice_loss）。两者都不再压同一批贴边像素。
# ---------------------------------------------------------------------------
def _shape_stats(mask, eps=1e-6):
    """软掩膜的形状统计量：(质量, 质心u, 质心v, muu, muv, mvv)。

    坐标归一化到 [0,1]（u = 行, v = 列），因此质心位移与二阶矩都无量纲，
    换分辨率、换中心都不用改权重。mask 是 (B,H,W) 的前景概率或 0/1 GT。
    """
    B, H, W = mask.shape
    u = torch.arange(H, device=mask.device, dtype=mask.dtype).view(1, H, 1) / max(1.0, H - 1.0)
    v = torch.arange(W, device=mask.device, dtype=mask.dtype).view(1, 1, W) / max(1.0, W - 1.0)
    m = mask.sum(dim=(1, 2))
    mu = (mask * u).sum(dim=(1, 2)) / (m + eps)
    mv = (mask * v).sum(dim=(1, 2)) / (m + eps)
    du = u - mu.view(B, 1, 1)
    dv = v - mv.view(B, 1, 1)
    muu = (mask * du * du).sum(dim=(1, 2)) / (m + eps)
    muv = (mask * du * dv).sum(dim=(1, 2)) / (m + eps)
    mvv = (mask * dv * dv).sum(dim=(1, 2)) / (m + eps)
    return m, mu, mv, muu, muv, mvv


def moment_shape_loss(logits, label, w_mass=0.5, w_cent=0.3, w_shape=0.2,
                      eps=1e-6, cap=2.0):
    """全局形状矩匹配损失（面积 / 质心 / 二阶中心矩），全部在软概率上算。

    三项都是无量纲相对误差，且各自截断在 cap（默认 2.0），空 GT 样本跳过：
        l_mass  = huber((A_p - A_g) / A_g)                       （相对面积，大误差线性增长）
        l_cent  = min(cap, |c_p - c_g|^2 / (muu_g + mvv_g))      （位移相对目标自身尺寸）
        l_shape = min(cap, Σ(m_p - m_g)^2 / (muu_g + mvv_g)^2)   （二阶矩按尺寸平方归一）
    归一化的关键：muv 在对称形状上约等于 0，若按组分做相对差不稳定；这里统一用
    目标的尺寸平方 (muu_g+mvv_g)^2 作分母，换形状、换尺度都不炸。
    设计意图：HD 尾部常由「孤立小块把面积/质心拽走」造成，区域项与距离项都只处罚
    错分像素本身，谁也不约束这个全局量；DDBE 改的是解码器高频分量，与形状统计
    完全不重叠，因此这是与 DDBE 可加性最干净的一条候选。
    """
    prob = torch.softmax(logits, dim=1)[:, 1]
    gt = (label > 0).float()
    if gt.dim() == 4:
        gt = gt[:, 0]
    if gt.shape[-2:] != prob.shape[-2:]:
        gt = F.interpolate(gt.unsqueeze(1), size=prob.shape[-2:], mode='nearest').squeeze(1)
    m_p, mu_p, mv_p, uu_p, uv_p, vv_p = _shape_stats(prob, eps)
    m_g, mu_g, mv_g, uu_g, uv_g, vv_g = _shape_stats(gt, eps)

    size_g = (uu_g + vv_g).clamp_min(1e-4)
    r_mass = (m_p - m_g) / (m_g + eps)
    l_mass = torch.clamp(r_mass, -5.0, 5.0)
    l_mass = torch.where(l_mass.abs() <= 1.0, l_mass.pow(2), 2.0 * l_mass.abs() - 1.0)
    l_cent = (((mu_p - mu_g).pow(2) + (mv_p - mv_g).pow(2)) / size_g).clamp(max=cap)
    l_shape = (((uu_p - uu_g).pow(2) + (vv_p - vv_g).pow(2)
                + 2.0 * (uv_p - uv_g).pow(2)) / size_g.pow(2)).clamp(max=cap)
    per = w_mass * l_mass.clamp(max=cap) + w_cent * l_cent + w_shape * l_shape
    valid = (m_g > 0.5).float()
    return (per * valid).sum() / valid.sum().clamp(min=1.0)


def band_dice_loss(logits, label, tau=2, eps=1e-6):
    """轮廓带 Dice（boundary-IoU 的软版本），只在 GT 轮廓 tau 像素带内严格计分。

    带内 GT 前景与背景各约一半，指标等价于「预测前景与 GT 前景在轮廓带的 IoU」：
        l = 1 - (2·Σ(p·g·B) + eps) / (Σ(p·B) + Σ(g·B) + eps)
    带外的误差不计（交给区域项）：梯度只落在轮廓带，不碰远处像素、也不碰全局
    面积，因此与 DDBE(lapf) 的作用面不重叠。注意它带内要求判对（不是「只要落
    tau 内就算对」的 surface-Dice 容差口径），tau 只决定计分带的宽度。
    """
    prob = torch.softmax(logits, dim=1)[:, 1]
    gt = (label > 0).float()
    if gt.dim() == 4:
        gt = gt[:, 0]
    if gt.shape[-2:] != prob.shape[-2:]:
        gt = F.interpolate(gt.unsqueeze(1), size=prob.shape[-2:], mode='nearest').squeeze(1)
    k = 2 * int(tau) + 1
    dil = F.max_pool2d(gt.unsqueeze(1), k, 1, k // 2).squeeze(1)
    ero = 1.0 - F.max_pool2d(1.0 - gt.unsqueeze(1), k, 1, k // 2).squeeze(1)
    band = (dil - ero).clamp(0.0, 1.0)
    num = 2.0 * (prob * gt * band).sum(dim=(1, 2)) + eps
    den = (prob * band).sum(dim=(1, 2)) + (gt * band).sum(dim=(1, 2)) + eps
    per = 1.0 - num / den
    valid = (gt.sum(dim=(1, 2)) > 0).float()
    return (per * valid).sum() / valid.sum().clamp(min=1.0)


def boundary_dou_loss(logits, label, alpha_floor=0.0, alpha_max=0.8, eps=1e-6):
    """Boundary Difference over Union 损失（Sun/Luo/Li, MICCAI 2023）。

    原文 Eq.(2):  L = (G∪P − G∩P) / (G∪P − α·G∩P)
    在 sigmoid 软概率上逐样本算：
        G∪P   = Σ(p + g − p·g)
        G∩P   = Σ(p·g)
        G∪P−G∩P = Σ(p + g − 2·p·g)        （软对称差 = 误配边界区）
    自适应 α（原文 Eq.(3)，并取官方实现的上截断 0.8）:
        α_raw = 1 − 2·C/S,  α = min(α_raw, alpha_max)，α_max 默认 0.8
        C = 内边界像素数：GT 前景里"十字 4 邻域中至少一个背景"的像素数
        （官方 _adaptive_size：十字核 [[0,1,0],[1,1,1],[0,1,0]] 卷积后乘 GT、
          去掉值==5 的全内部像素，再计数；S = GT 前景像素数）。
    α 只由常量 GT 决定、不参与梯度。官方按整卷聚合 C/S；本项目是 2D 逐切片，
    故逐样本算（每个 batch 元素对应一张切片，是 3D 整卷口径的 2D 自然对应）。
    与 Dice 的关系（原文 §2.3）: 令 α'=1−α，
        L = 1 − α'·S_I/(S_D + α'·S_I)，α'→1 退化为 Dice，α<1 时更盯 S_D/边界。
    """
    prob = torch.softmax(logits, dim=1)[:, 1]
    gt = (label > 0).float()
    if gt.dim() == 4:
        gt = gt[:, 0]
    if gt.shape[-2:] != prob.shape[-2:]:
        gt = F.interpolate(gt.unsqueeze(1), size=prob.shape[-2:], mode='nearest').squeeze(1)
    dims = (1, 2)
    inter = (prob * gt).sum(dim=dims)
    diff = (prob + gt - 2.0 * prob * gt).sum(dim=dims)   # G∪P − G∩P
    union = (prob + gt - prob * gt).sum(dim=dims)        # G∪P
    size = gt.sum(dim=dims)                              # S
    # C：官方口径的内边界像素数（十字核卷积，仅 GT 前景计数，去掉全内部==5）
    k = torch.tensor([[0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]],
                     device=gt.device, dtype=gt.dtype).view(1, 1, 3, 3)
    Y = F.conv2d(gt.unsqueeze(1), k, padding=1).squeeze(1) * gt
    C = ((Y > 0) & (Y < 5)).sum(dim=dims).to(gt.dtype)     # 内边界像素数
    alpha = torch.minimum(1.0 - 2.0 * C / (size + eps),
                          torch.full_like(size, float(alpha_max)))
    alpha = alpha.clamp(min=float(alpha_floor))
    per = diff / (union - alpha * inter + eps)
    valid = (size > 0.5).float()
    return (per * valid).sum() / valid.sum().clamp(min=1.0)


def soft_skeleton_recall_loss(logits, label, tube_radius=2, eps=1e-6):
    """Skeleton Recall Loss（Kirchhoff et al., ECCV 2024）。

    原文 Eq.(1):  L_SkelRecall = -(1/|C|) Σ_c [ Σ_i Y_skel,i,c·Ŷ_i,c / Σ_i Y_skel,i,c ]
    Y_skel 是 GT 的"管道骨架"（Algorithm 1）：
        Ybin = GT>0 → skeletonize(Ybin) → dilate(菱形核 r=2) → ×GT（多类再按类归属）
    Ŷ 为预测软概率。即：强制预测尽量覆盖 GT 骨架 ⇒ 保连通性。
    骨架由常量 GT 决定、不参与梯度；本项目 2D 逐切片，用 skimage 在 CPU 上逐样本算
    （224² 每张约 1–2 ms），按官方口径 radius=2。
    返回负的 soft recall（值域约 [-1,0]，越小=骨架覆盖越全）。
    """
    from skimage.morphology import skeletonize, dilation
    prob = torch.softmax(logits, dim=1)[:, 1]
    gt = (label > 0).detach().cpu().numpy()
    if gt.ndim == 4:
        gt = gt[:, 0]
    r = int(tube_radius)
    if r > 0:
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        fp = (np.abs(yy) + np.abs(xx)) <= r          # 菱形（L1 球）核，与官方一致
    else:
        fp = None
    skels = np.zeros_like(gt, dtype=bool)
    for i in range(gt.shape[0]):
        g = gt[i] > 0
        if not g.any():
            continue
        s = skeletonize(g)
        if fp is not None:
            s = dilation(s, footprint=fp)
        skels[i] = s & g                              # 骨架×GT（多类去混类的 2D 版）
    skel_t = torch.from_numpy(skels.astype(np.float32)).to(prob.device)
    num = (prob * skel_t).sum(dim=(1, 2))
    den = skel_t.sum(dim=(1, 2))
    rec = (num + eps) / (den + eps)
    valid = (den > 0.5).float()
    return -((rec * valid).sum() / valid.sum().clamp(min=1.0))


# ============================================================================
# 2026-11-28 新增：三项「文献族」附加损失（R50 上找稳定增益的第三轮）
#   ① Poly-1（Leng et al., ICLR 2022）           ε·(1 − p_t)
#   ② 软周长匹配（Perimeter loss, MIDL/OpenReview） ((P̂ − P_gt)/P_gt)^2
#   ③ 边缘梯度对齐（ShapeField npj 2025 / FocusSDF 2025） 1 − |cos(∇p, ∇I)|
#
# 三项都只读 logits / label / image，不改变主损失的结构与权重，属于「挂在主损失
# 之外」的加项；权重全部由命令行显式给出，默认 0（逐位不变）。
#
# 为什么选这三族（相对已有负结果）：
#   · 逐像素重加权（focal / 边界带 / CVaR / 距离图）在预训练 R50 上已 32 条 run 全负，
#     它们改的是「谁被罚得更重」，梯度方向与 Dice 高度共线（cos=0.64）。
#   · ① 改的是置信度分布本身（PolyLoss 在 ImageNet-21K 预训练骨干上仍有正向读数）；
#   · ② 改的是形状整体量（周长），压的是毛刺而非逐点位移；
#   · ③ 引入的是图像自身的梯度方向作为监督信号，是唯一「带新信息」的一条，
#     与「39/40 难例是强边上贴错位置」的诊断直接对应。
# ============================================================================

def _label_prob_pair(logits, label):
    """返回 (两通道概率, 前景张量[B,1,H,W])；label 兼容 one-hot 与单通道。"""
    prob = torch.softmax(logits, dim=1)
    gt = label.float()
    if gt.dim() == 4 and gt.shape[1] > 1:
        fg = gt[:, 1:2]
    elif gt.dim() == 4:
        fg = gt[:, 0:1]
    else:
        fg = gt.unsqueeze(1)
    return prob, fg


def poly1_term(logits, label, eps=1.0):
    """Poly-1：ε·(1 − p_t)。p_t 为目标类的预测概率，值域 [0, ε]，贴正确时趋 0。"""
    prob, fg = _label_prob_pair(logits, label)
    pt = prob[:, 1:2] * fg + prob[:, 0:1] * (1.0 - fg)
    return float(eps) * (1.0 - pt).mean()


def _tv_perimeter(m):
    """软周长：概率图的水平/垂直总变差，单位像素；与二值轮廓周长同一算子、同一量纲。"""
    dims = tuple(range(1, m.ndim))
    dx = (m[..., :, 1:] - m[..., :, :-1]).abs().sum(dim=dims)
    dy = (m[..., 1:, :] - m[..., :-1, :]).abs().sum(dim=dims)
    return dx + dy


def perimeter_match_loss(logits, label, eps=1e-6):
    """预测软周长与标注周长的相对平方误差（逐例算、再取均值）。

    与逐点距离项的区别：它只约束「形状该有多长」，不指定每个点该往哪走，
    因此不会与 Dice 的梯度方向共线，压的是毛刺与断裂。
    """
    prob, fg = _label_prob_pair(logits, label)
    pp = _tv_perimeter(prob[:, 1:2])
    pg = _tv_perimeter(fg)
    rel = (pp - pg) / (pg.clamp(min=1.0) + eps)
    return (rel * rel).mean()


def _sobel_xy(m):
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
                      device=m.device, dtype=m.dtype).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2).contiguous()
    p = F.pad(m, (1, 1, 1, 1), mode='replicate')
    return F.conv2d(p, kx, groups=1), F.conv2d(p, ky, groups=1)


def edge_gradient_align_loss(logits, image, smooth=1, eps=1e-6):
    """边缘梯度对齐：让预测的概率梯度方向与图像梯度方向共线（正负不限）。

    图像侧先做 3×3 均值平滑（超声散斑的空间相关噪声会污染单像素梯度），
    再取 Sobel 梯度；权重是图像梯度幅值本身（不设阈值，避免再引一个超参），
    所以「强边上的方向不一致」自动被放大，「平坦区」自动被忽略。
    cos 取绝对值：斑块边界可能是亮到暗，也可能是暗到亮，两侧极性都合法。
    值域 [0, 2]，方向完全一致时为 0。
    """
    prob = torch.softmax(logits, dim=1)[:, 1:2]
    img = image.mean(dim=1, keepdim=True) if image.shape[1] > 1 else image
    if int(smooth) > 0:
        # 两侧必须同尺度平滑：只平滑图像会把「图像边 3px 宽、预测边 1px 锐」误判成方向不一致，
        # 从而产生一个与位置无关的常数底噪，并持续把预测边往「变糊」的方向推。
        img = F.avg_pool2d(img, 3, 1, 1)
        prob = F.avg_pool2d(prob, 3, 1, 1)
    if img.shape[-2:] != prob.shape[-2:]:
        img = F.interpolate(img, size=prob.shape[-2:], mode='bilinear', align_corners=False)
    gx, gy = _sobel_xy(img)
    mag = torch.sqrt(gx * gx + gy * gy + eps)
    w = mag / (mag.mean(dim=(1, 2, 3), keepdim=True) + eps)
    px, py = _sobel_xy(prob)
    pm = torch.sqrt(px * px + py * py + eps)
    cos = (px * gx + py * gy).abs() / (pm * mag + eps)
    per = (w * (1.0 - cos)).sum(dim=(1, 2, 3)) / (w.sum(dim=(1, 2, 3)) + eps)
    return per.mean()


# ---------------------------------------------------------------------------
# 路径长度护栏
#
# Windows 单条路径上限 260 字符。快照目录名由参数逐段拼接，长组合（rhd 调度、
# bl 调度、hyb、topk 等）叠到 175 字符时，全路径已经 219，再加子项
# "/log/events.out.tfevents.<时间戳>.<主机名>"（约 45 字符）就越界：tensorboardX
# 能建出目录，但开 events 文件时抛 FileNotFoundError，整条臂启动即崩。
#
# 只有转绝对路径不够（那只折掉 '..'，长度照样顶线）。这里做三件事：
#   1) 目录全路径压进预算（PATH_BUDGET），超了才截断，截断用哈希保证唯一；
#   2) 建目录失败时改用 Windows 扩展长度前缀 '\\?\' 重试；
#   3) 张量板写入三级降级，最差退化成空写入器 —— 训练不因日志落盘失败而中断。
# ---------------------------------------------------------------------------
PATH_BUDGET = 200


def _ext_path(p):
    """给绝对路径加 Windows 扩展长度前缀，绕开 MAX_PATH。"""
    p = os.path.abspath(p)
    if os.name != 'nt' or p.startswith('\\\\?\\'):
        return p
    return '\\\\?\\UNC' + p[1:] if p.startswith('\\\\') else '\\\\?\\' + p


def makedirs_long(p):
    """建目录：先常规方式，失败再走扩展长度前缀。"""
    try:
        os.makedirs(p, exist_ok=True)
    except OSError:
        os.makedirs(_ext_path(p), exist_ok=True)


def shorten_dir_path(path, budget=PATH_BUDGET, verbose=True):
    """把过长的快照目录路径压进字符预算。

    只有超预算才动手：保留头部（宿主/数据/协议，一眼能认出是哪条臂）与尾部
    （模块标记，例如 rhd64s、blschlinear），中间换成 8 位名字哈希，唯一性由哈希
    保证；未超预算的路径原样返回，因此普通臂的目录名不会变。
    """
    ap = os.path.abspath(path)
    if len(ap) <= budget:
        return ap
    parent, base = os.path.split(ap)
    room = budget - len(parent) - 1
    if room < 30:
        # 父目录本身就吃掉预算：只能整体压成 短名~哈希
        digest = hashlib.md5(base.encode('utf-8')).hexdigest()[:8]
        newbase = base[:max(8, room - 9)].rstrip('_-~') + '~' + digest
    else:
        digest = hashlib.md5(base.encode('utf-8')).hexdigest()[:8]
        tail = min(60, max(12, room // 3))
        head = room - tail - 10            # '~' + 8 位哈希 + '_'
        if head < 16:
            head = 12
            tail = max(6, room - head - 10)
        newbase = (base[:head].rstrip('_-~') + '~' + digest + '_'
                   + base[-tail:].lstrip('_-~'))
    out = os.path.join(parent, newbase[:room])
    if verbose:
        logging.warning('[path] 快照目录名过长 %d 字符，已压到 %d：%s',
                        len(ap), len(out), os.path.basename(out))
    return out


class _NullWriter(object):
    """张量板兜底：任何写盘失败都不该中断训练。"""

    def __getattr__(self, name):
        return lambda *a, **k: None


def open_summary_writer(log_dir):
    """开张量板，三级降级：常规 → 扩展长度前缀 → 空写入器。"""
    from tensorboardX import SummaryWriter

    makedirs_long(log_dir)
    for candidate in (log_dir, _ext_path(log_dir)):
        try:
            return SummaryWriter(candidate)
        except Exception as exc:  # 名字过长、权限、磁盘满都在这一层兜住
            logging.warning('[tb] SummaryWriter 打不开 %s（%s），尝试降级', candidate, exc)
    logging.warning('[tb] 本轮不写张量板，训练继续')
    return _NullWriter()


# ---------------------------------------------------------------- ABL
# Active Boundary Loss（Wang et al., AAAI 2022, arXiv 2102.02696）：
# 每轮从当前预测里检测边界像素，并在 8 邻域里用 GT 边界距离图给每个边界像素
# 指定一个"往 GT 移动一步"的方向类别，用交叉熵监督方向头。与静态的
# Boundary Loss（距离图加权）区别在于监督目标随预测边界逐轮变化。
_ABL_OFFSETS = ((-1, 0), (1, 0), (0, -1), (0, 1),
                (-1, -1), (-1, 1), (1, -1), (1, 1))


def _shift2d(x, dy, dx, fill=0.0):
    """把 x (B,C,H,W) 平移 (dy,dx)，越界填 fill。"""
    b, c, h, w = x.shape
    out = x.new_full((b, c, h, w), fill)
    ys0, ys1 = max(0, -dy), h - max(0, dy)
    yd0, yd1 = max(0, dy), h - max(0, -dy)
    xs0, xs1 = max(0, -dx), w - max(0, dx)
    xd0, xd1 = max(0, dx), w - max(0, -dx)
    if ys0 < ys1 and xs0 < xs1:
        out[:, :, yd0:yd1, xd0:xd1] = x[:, :, ys0:ys1, xs0:xs1]
    return out


def gt_boundary_distance(label):
    """GT 边界距离图 D^g：每个像素到最近 GT 边界像素的欧氏距离（像素单位）。

    label: (B,H,W) 或 (B,1,H,W)，0/1。返回 float32 (B,H,W)。
    全空 GT 的样本返回全 0，由调用方用前景掩码剔除。
    """
    from scipy import ndimage as ndi
    m = (label.detach().cpu().numpy() > 0)
    if m.ndim == 4:
        m = m[:, 0]
    out = np.zeros(m.shape, dtype=np.float32)
    for i in range(m.shape[0]):
        if not m[i].any():
            continue
        er = ndi.binary_erosion(m[i], structure=np.ones((3, 3), bool), border_value=0)
        bd = m[i] & ~er
        if not bd.any():
            continue
        out[i] = ndi.distance_transform_edt(~bd).astype(np.float32)
    return torch.from_numpy(out)


def abl_predict_targets(logits, label, thr=0.1):
    """ABL 的边界选择与方向标签（拆出来供调试/冒烟核对）。

    返回 (sel, target, dg)：sel (B,H,W) bool = 需要监督的预测边界像素；
    target (B,H,W) long ∈ [0,7] = 8 邻域里使 GT 边界距离最小的方向；
    dg (B,H,W) = GT 边界距离图。方向类序与 _ABL_OFFSETS 一致：
    0 上 / 1 下 / 2 左 / 3 右 / 4 左上 / 5 右上 / 6 左下 / 7 右下。
    """
    if label.dim() == 4:
        label = label[:, 0]
    if logits.shape[1] != 2:
        raise ValueError('ABL 需要 2 类 logits，实际 %s' % (tuple(logits.shape),))
    device = logits.device
    p = torch.softmax(logits, dim=1)
    logp = torch.log(p + 1e-6)

    # 预测边界：4 邻域 KL(p_i || p_j) 的最大值超过阈值（论文 Eq.1 的硬判决）。
    # 用 replicate padding，避免图像边缘被零填充误判成边界。
    h, w = p.shape[-2:]
    pp = F.pad(p, (1, 1, 1, 1), mode='replicate')
    kl_max = torch.zeros_like(p[:, :1])
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        pj = pp[:, :, 1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        kl = (p * (logp - torch.log(pj + 1e-6))).sum(1, keepdim=True)
        kl_max = torch.maximum(kl_max, kl)
    pdb = kl_max[:, 0] > float(thr)

    dg = gt_boundary_distance(label).to(device=device, dtype=logits.dtype)
    # 邻居采样：class j 取 dg[p + Δ_j]，因此把 dg 反向平移 (−Δ) 后对齐到 p
    cand = torch.stack([_shift2d(dg.unsqueeze(1), -dy, -dx, fill=1e6)[:, 0]
                        for dy, dx in _ABL_OFFSETS], dim=1)   # (B,8,H,W)
    best_d, target = cand.min(dim=1)                          # (B,H,W), (B,H,W)
    valid = best_d < dg - 1e-6
    has_fg = (label > 0).flatten(1).any(dim=1)                # (B,)
    sel = pdb & valid & has_fg[:, None, None]
    return sel, target, dg


def active_boundary_loss(logits, dir_logits, label, thr=0.1):
    """ABL 方向项：只在当前预测边界像素上监督 8 类邻域移动方向。

    logits: (B,2,H,W) 分割 logits；dir_logits: (B,8,H,W)；label: (B,H,W)/(B,1,H,W)。
    返回 (loss, 边界像素数, 涉及样本数)；无可用边界像素时 loss 为 0 且保留计算图。
    """
    if dir_logits.shape[1] != 8:
        raise ValueError('ABL 需要 8 方向 logits，实际 %s' % (tuple(dir_logits.shape),))
    sel, target, _ = abl_predict_targets(logits, label, thr=thr)
    n_pix = int(sel.sum().item())
    if n_pix == 0:
        return dir_logits.sum() * 0.0, 0, 0
    d_flat = dir_logits.permute(0, 2, 3, 1).reshape(-1, 8)[sel.reshape(-1)]
    t_flat = target.reshape(-1)[sel.reshape(-1)]
    loss = F.cross_entropy(d_flat, t_flat)
    n_smp = int(sel.flatten(1).any(dim=1).sum().item())
    return loss, n_pix, n_smp

