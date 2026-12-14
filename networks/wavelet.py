"""Haar 小波算子（供 FGR / DDBE / WRDM 的频带支与边缘图使用）。

不引入第三方小波库，用固定 2x2 卷积核实现，可 GPU、无参数、可逆。
纯 Laplacian 算子已拆到 networks/lap.py。
"""
import torch
import torch.nn.functional as F

# 分析滤波器（4, 1, 2, 2）：LL / LH / HL / HH
_HAAR = torch.tensor(
    [
        [[0.5, 0.5], [0.5, 0.5]],
        [[0.5, 0.5], [-0.5, -0.5]],
        [[0.5, -0.5], [0.5, -0.5]],
        [[0.5, -0.5], [-0.5, 0.5]],
    ],
    dtype=torch.float32,
)


def _filters(device):
    return _HAAR.to(device=device).unsqueeze(1)


def haar_dwt(x):
    """x: (B,1,H,W) -> (LL, [LH, HL, HH])，H/W 为偶数"""
    w = _filters(x.device)
    bands = F.conv2d(x, w, stride=2)
    return bands[:, 0:1], [bands[:, 1:2], bands[:, 2:3], bands[:, 3:4]]


def haar_dwt_channels(x):
    """x: (B,C,H,W) -> (LL, [LH, HL, HH])，逐通道 Haar 分解（depthwise，H/W 为偶数）"""
    c = x.shape[1]
    # 逐通道复制 4 个滤波器：group i 的 4 个核 → (4C, 1, 2, 2)
    w = _HAAR.to(device=x.device, dtype=x.dtype).unsqueeze(1).repeat(c, 1, 1, 1, 1).view(4 * c, 1, 2, 2)
    bands = F.conv2d(x, w, stride=2, groups=c)
    b, _, h, wd = bands.shape
    bands = bands.view(b, c, 4, h, wd)
    return bands[:, :, 0], [bands[:, :, 1], bands[:, :, 2], bands[:, :, 3]]


def haar_idwt(ll, details):
    """Haar 逆变换：四个子带各自转置卷积（depthwise）后相加"""
    w = _filters(ll.device).permute(0, 1, 2, 3)  # (4, 1, 2, 2)
    bands = torch.cat([ll] + list(details), dim=1)
    return F.conv_transpose2d(bands, w, stride=2, groups=4).sum(dim=1, keepdim=True)


def _standardize(x, eps=1e-6):
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    std = x.std(dim=(1, 2, 3), keepdim=True).clamp_min(eps)
    return (x - mean) / std


def db2_lf_hf(x, lf_weight=0.0):
    """图像域 1 级 db2 DWT/IDWT，返回 (LF, HF)，与 XNet/GobletNet 官方预处理一致。

    官方仓库用 pywt.dwt2/idwt2(db2, mode='symmetric') 离线生成两张图；
    这里在 forward 内现算，训练/测试同口径。重建后逐样本 z-score。
    """
    import numpy as np
    import pywt

    arr = x.detach().cpu().numpy()
    if arr.ndim == 4:
        arr = arr[:, 0]
    lfs, hfs = [], []
    for img in arr:
        ll, (lh, hl, hh) = pywt.dwt2(img, 'db2', mode='symmetric')
        zero = np.zeros_like(lh)
        lf = pywt.idwt2((ll, (zero, zero, zero)), 'db2', mode='symmetric')
        hf = pywt.idwt2((lf_weight * ll, (lh, hl, hh)), 'db2', mode='symmetric')
        lfs.append(lf)
        hfs.append(hf)
    lf = torch.from_numpy(np.stack(lfs)[:, None]).to(device=x.device, dtype=x.dtype)
    hf = torch.from_numpy(np.stack(hfs)[:, None]).to(device=x.device, dtype=x.dtype)
    return _standardize(lf), _standardize(hf)


def laplacian_split_channels(x):
    """模块内可替换 Haar 的拉普拉斯分解：(B,C,H,W) -> (LL, [D,D,D])。

    接口与 `haar_dwt_channels` 逐位对齐（4 个子带、半分辨率、同通道数）：
      - 高频基直接复用 4 邻域 Laplacian 幅值 + 逐样本 z-score；
      - abs+标准化后 2×2 均值池化到半分辨率；
      - LL 仍返回 Haar 低通，保证单变量替换只改高频基、不动低频通路；
      - 三个细节槽共享同一幅幅值图，等价于「只要一个方向无关的拉普拉斯响应」。
    零参数。历史 split 口径恢复用（2026-12-01 用户要求回撤删除）。
    """
    if x.shape[-2] % 2 != 0 or x.shape[-1] % 2 != 0:
        x = F.interpolate(x, size=(x.shape[-2] // 2 * 2, x.shape[-1] // 2 * 2),
                          mode='bilinear', align_corners=False)
    c = x.shape[1]
    k = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]],
                     device=x.device, dtype=x.dtype).view(1, 1, 3, 3)
    m = F.conv2d(x, k.repeat(c, 1, 1, 1), padding=1, groups=c).abs()
    m = _standardize(m)
    d = F.avg_pool2d(m, 2)
    ll, _ = haar_dwt_channels(x)
    return ll, [d, d, d]


def build_hf_image(x, log_domain=True, lf_weight=0.0):
    """输入 (B,1,H,W) 归一化原图，输出 (B,1,H,W) 的小波高频重建图。

    对数域做 1 级 Haar 分解，把近似子带 LL 置零后 IDWT 重建 —— 得到的是与原图
    同分辨率、只含高频成分的「高频图」。

    lf_weight = λ（H = HL+LH+HH+λ·LL）：>0 时高频图掺回少量
    低频，缓解纯高频图信息量过稀。
    默认 0.0，即纯高频。

    为什么不直接用细节能量图（sqrt(LH²+HL²+HH²)）：能量图丢了方向与符号，
    只剩「哪里有高频」，没有「高频往哪个方向走」，边缘朝向信息丢光。
    """
    if x.shape[-1] % 2 != 0 or x.shape[-2] % 2 != 0:
        x = F.interpolate(x, size=(x.shape[-2] // 2 * 2, x.shape[-1] // 2 * 2),
                          mode="bilinear", align_corners=False)

    if log_domain:
        x_pos = x - x.amin(dim=(2, 3), keepdim=True) + 1e-3
        xl = torch.log1p(x_pos)
    else:
        xl = x

    ll, details = haar_dwt(xl)
    hf = haar_idwt(lf_weight * ll, details)   # λ=0 → LL 置零只剩高频；λ>0 → 少量低频回灌
    if log_domain:
        hf = torch.expm1(hf)
    return _standardize(hf)
