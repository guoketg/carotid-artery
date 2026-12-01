"""
纯 Laplacian 算子：4 邻域拉普拉斯幅值。

本模块只做一件事：对特征图逐通道卷 [[0,1,0],[1,-4,1],[0,1,0]] 取幅值。
不拆子带、不返回 LL、不池化回填、不与 Haar/小波接口对齐。
"""
import torch
import torch.nn.functional as F


def laplacian_mag(x):
    """(B,C,H,W) -> (B,C,H,W)，逐通道 4 邻域 Laplacian 幅值（未标准化）。"""
    c = x.shape[1]
    k = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]],
                     device=x.device, dtype=x.dtype).view(1, 1, 3, 3)
    return F.conv2d(x, k.repeat(c, 1, 1, 1), padding=1, groups=c).abs()


def laplacian_full_channels(x):
    """(B,C,H,W) -> (B,C,H,W)，全分辨率 lap 幅值 + 逐样本 z-score。"""
    m = laplacian_mag(x)
    mean = m.mean(dim=(1, 2, 3), keepdim=True)
    std = m.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
    return (m - mean) / std
