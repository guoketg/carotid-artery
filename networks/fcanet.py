# -*- coding: utf-8 -*-
"""FcaNet: Frequency Channel Attention Networks (Qin et al., ICCV 2021) 核心模块复现。

按原论文 Eq.(4)(11)(13) 与官方实现口径：
- GAP 是 2D DCT 最低频分量 (0,0) 的特例；
- 将通道分组，每组分配一个固定的 2D DCT 频率分量（top16 频点表），
  对 7×7 空间 tile 做加权求和得到多谱通道描述子；
- 描述子经 1×1 Conv → ReLU → 1×1 Conv → Sigmoid 得通道注意力；
- 固定 DCT 权重以 buffer 保存，不引入额外可训练参数（与 SENet 参数/计算量同级）。
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# 官方 FcaNet get_freq_indices('top16')：按论文两步准则选出的 16 个 DCT 频点
# （频点坐标定义在 7×7 DCT tile 上，坐标顺序对应 x/width 与 y/height 两个方向）
_TOP16_X = (0, 0, 6, 0, 0, 1, 1, 4, 5, 1, 3, 0, 0, 0, 3, 2)
_TOP16_Y = (0, 1, 0, 5, 2, 0, 2, 0, 0, 6, 0, 4, 6, 3, 5, 2)


def get_freq_indices(method="top16"):
    """返回选定频率分量的 (u, v) 下标列表；本地复现只使用论文推荐的 top16。"""
    if method != "top16":
        raise ValueError("FcaNet 复现仅内置 top16 频点表，收到: %r" % (method,))
    return list(_TOP16_X), list(_TOP16_Y)


def _dct_basis_1d(n, k):
    """长度为 n、频率为 k 的正交归一 DCT-II 一维基。"""
    pos = torch.arange(n, dtype=torch.float32) + 0.5
    basis = torch.cos(math.pi * k * pos / n)
    norm = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
    return basis * norm


def get_dct_weights(dct_w, dct_h, channel, mapper_x, mapper_y):
    """构造固定 DCT 权重，形状 (1, channel, dct_h, dct_w)。

    第 c 个通道使用频点 (mapper_y[c % n], mapper_x[c % n]) 的二维 DCT 基，
    等价于将通道均分为 n 组、每组使用一个频率分量。
    """
    n_freq = len(mapper_x)
    assert channel % n_freq == 0, "channel (%d) 需能被频率数 (%d) 整除" % (channel, n_freq)
    weights = torch.zeros(1, channel, dct_h, dct_w, dtype=torch.float32)
    cache = {}
    for c in range(channel):
        u = mapper_y[c % n_freq]
        v = mapper_x[c % n_freq]
        key = (u, v)
        if key not in cache:
            cache[key] = torch.outer(_dct_basis_1d(dct_h, u), _dct_basis_1d(dct_w, v))
        weights[0, c] = cache[key]
    return weights


class MultiSpectralAttentionLayer(nn.Module):
    """FcaNet 多谱通道注意力（可替换 SENet 的 SE 层）。

    输入 x: (N, C, H, W)，空间尺寸不是 dct_h×dct_w 时先自适应平均池化到该 tile。
    """

    def __init__(self, channel, dct_h, dct_w, reduction=16, freq_sel_method="top16"):
        super().__init__()
        self.channel = channel
        self.dct_h = dct_h
        self.dct_w = dct_w
        self.reduction = reduction
        mapper_x, mapper_y = get_freq_indices(freq_sel_method)
        self.pre_computed_dct_weights = get_dct_weights(dct_w, dct_h, channel, mapper_x, mapper_y)
        self.fc = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        if x.shape[-2] != self.dct_h or x.shape[-1] != self.dct_w:
            x_pooled = F.adaptive_avg_pool2d(x, (self.dct_h, self.dct_w))
        else:
            x_pooled = x
        # 多谱描述子：逐通道与固定 2D DCT 基加权求和
        y = torch.sum(x_pooled * self.pre_computed_dct_weights.to(x_pooled), dim=(2, 3))
        y = y.unsqueeze(-1).unsqueeze(-1)
        return x * self.fc(y)
