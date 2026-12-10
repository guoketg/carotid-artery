"""cbDice（Centerline Boundary Dice，MICCAI 2024）的损失实现。

论文：Shi et al., Centerline Boundary Dice Loss for Vascular Segmentation, MICCAI 2024.
官方代码：https://github.com/PengchengShi1220/cbDice （loss/cbdice_loss.py）

本文件只做两件事：
1. 按官方 `SoftcbDiceLoss` 的算式逐项复现（骨架权重、Tprec/Tsens、combine_tensors 全部照抄）；
2. 把官方依赖的 MONAI `distance_transform_edt` 换成本机已有的 scipy 实现，
   把 nnU-Net 的 `SoftSkeletonize` 换成 clDice 的形态学软骨架（官方注释里的第二种方案，
   iter_=10），以适配本项目 venv。

官方 `get_weights` 里的距离变换作用在**阈值化后的硬掩膜**上（`mask = prob > 0.5`），
本身不参与反传；梯度只经由 `mask_prob` / `skel_prob` 回传，因此用 CPU scipy 的 EDT
不改变梯度路径，只影响权重图的数值。

返回值为 `1 + (-2·Tprec·Tsens/(Tprec+Tsens))`，落在 [0, 1]：
完全重合时为 0，完全不重合时约为 1，可直接用 `--cbdice_w` 与 A0 主损失同量纲相加。
"""

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi


def _soft_erode(img):
    p1 = -F.max_pool2d(-img, kernel_size=(3, 1), stride=(1, 1), padding=(1, 0))
    p2 = -F.max_pool2d(-img, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1))
    return torch.min(p1, p2)


def _soft_dilate(img):
    return F.max_pool2d(img, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))


def _soft_open(img):
    return _soft_dilate(_soft_erode(img))


def _soft_skel(img, iters):
    """clDice 的形态学软骨架（官方 soft_skeleton.py 的等价实现）。"""
    img1 = _soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(int(iters)):
        img = _soft_erode(img)
        img1 = _soft_open(img)
        skel = skel + F.relu(img - img1)
    return skel - _soft_open(skel)


def _edt_batch(mask):
    """逐样本欧氏距离变换（到最近背景），输入 (B,H,W) 的 0/1 张量。"""
    arr = mask.detach().cpu().numpy().astype(np.float32)
    out = np.zeros(arr.shape, dtype=np.float32)
    for i in range(arr.shape[0]):
        out[i] = ndi.distance_transform_edt(arr[i])
    return torch.from_numpy(out).to(device=mask.device, dtype=torch.float32)


def _get_weights(mask_input, skel_input, prob_flag=True):
    """官方 get_weights 的逐项复现。"""
    if prob_flag:
        mask_prob = mask_input
        skel_prob = skel_input
        mask = (mask_prob > 0.5).int()
        skel = (skel_prob > 0.5).int()
    else:
        mask = mask_input
        skel = skel_input

    distances = _edt_batch(mask.float())
    distances[mask == 0] = 0
    skel_radius = torch.zeros_like(distances)
    skel_radius[skel == 1] = distances[skel == 1]
    dist_map_norm = torch.zeros_like(distances)
    skel_R_norm = torch.zeros_like(skel_radius)
    I_norm = torch.zeros_like(mask, dtype=torch.float32)
    for i in range(skel_radius.shape[0]):
        di = distances[i].clone()
        si = skel_radius[i]
        rmax = max(float(si.max()), 1.0)
        rmin = max(float(si.min()), 1.0)
        di[di > rmax] = rmax
        dist_map_norm[i] = di / rmax
        skel_R_norm[i] = si / rmax
        # 官方 2024 更新后的线性反比：I_norm = (rmax - r + rmin) / rmax
        I_norm[i] = (rmax - si + rmin) / rmax
    I_norm[skel == 0] = 0

    if prob_flag:
        return dist_map_norm * mask_prob, skel_R_norm * mask_prob, I_norm * skel_prob
    return dist_map_norm * mask, skel_R_norm * mask, I_norm * skel


def _combine_tensors(A, B, C):
    A_C = A * C
    B_C = B * C
    D = B_C.clone()
    mask_ac = (A != 0) & (B == 0)
    D[mask_ac] = A_C[mask_ac]
    return D


def soft_cbdice_loss(logits, label, iters=10, smooth=1.0):
    """logits: (B,2,H,W)；label: (B,H,W) 或 (B,1,H,W)。返回 [0,1] 的标量损失。"""
    if label.dim() == 4:
        label = label[:, 0]
    y_prob = torch.softmax(logits, dim=1)[:, 1]  # (B,H,W) 前景概率

    with torch.no_grad():
        y_true = (label.float() > 0.5).float()
        y_hard = (y_prob > 0.5).float()
        skel_pred = _soft_skel(y_hard.unsqueeze(1), iters).squeeze(1)
        skel_true = _soft_skel(y_true.unsqueeze(1), iters).squeeze(1)

    skel_pred_prob = skel_pred * y_prob
    q_vl, q_slvl, q_sl = _get_weights(y_true, skel_true, prob_flag=False)
    q_vp, q_spvp, q_sp = _get_weights(y_prob, skel_pred_prob, prob_flag=True)

    w_tprec = (torch.sum(q_sp * q_vl) + smooth) / (
        torch.sum(_combine_tensors(q_spvp, q_slvl, q_sp)) + smooth)
    w_tsens = (torch.sum(q_sl * q_vp) + smooth) / (
        torch.sum(_combine_tensors(q_slvl, q_spvp, q_sl)) + smooth)
    cb = -2.0 * (w_tprec * w_tsens) / (w_tprec + w_tsens + 1e-8)
    return 1.0 + cb
