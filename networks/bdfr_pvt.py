"""BDFR-Net 的 PVTv2-B2 版本（论文原骨干），2026-12-12 按要求补的公平对照。

原文（MICCAI 2026 投稿，胎儿超声）：单骨干 PVT-B2；在特征级做 DDBE（ECA 抑散斑 →
Haar 高频支 + 低频支 + 空间上下文支）；skip 上用 ACAM 做跨层对齐。本文件沿用项目已有
的 DDBEv2 / ACAMv2 实现（networks/bdfr_v2.py），只把编码器换成 PVTv2-B2（ImageNet
预训练，timm 实现），解码器为级联式：每级先双线性上采样到 skip 分辨率、经 ACAM 对齐
后拼接，再过 DDBE。

与 R50 版（--bdfr_v2 1：ResNet-50 + DecoderCup + DDBE×4 + ACAM）的差别只在编码器与
解码器拓扑，DDBE / ACAM 的公式与超参（Haar、ECA reduction 16）完全一致。

注：DDBEv2 内部是 Haar 分解 + 转置卷积回到原分辨率，属分辨率保持算子，因此上采样由
解码器显式完成；最深一级 7×7 不做 DDBE（7 为奇数，Haar 分解会得到 3，重建后对不齐），
直接插值到 14×14 后与 f3 拼接。
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bdfr_v2 import ACAMv2, DDBEv2


class BDFRPvt(nn.Module):
    """PVTv2-B2 → 三级 DDBE + 三级 ACAM → 224² 两类 logits。"""

    def __init__(self, num_classes=2, pretrained=True, acam=True, in_ch=1):
        super().__init__()
        # 本机访问 huggingface.co 超时，hf-mirror.com 可用；只在本模块内设置，不影响其它宿主
        os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
        import timm
        self.encoder = timm.create_model('pvt_v2_b2', pretrained=bool(pretrained),
                                         features_only=True, in_chans=in_ch)
        c1, c2, c3, c4 = self.encoder.feature_info.channels()   # 64, 128, 320, 512

        # 7²/512 → 14²/256（最深一级只有 7×7，直接插值，不做 DDBE）
        self.proj4 = nn.Conv2d(c4, 256, 1, bias=False)

        # skip 对齐：ACAM(g=编码 skip, x=当前解码特征)，输出落到解码特征通道
        self.use_acam = bool(acam)
        if self.use_acam:
            self.acam3 = ACAMv2(c3, 256)
            self.acam2 = ACAMv2(c2, 256)
            self.acam1 = ACAMv2(c1, 192)

        # 14²：merge → 256 → DDBE（分辨率保持）
        # ACAM 会把 skip 投到解码特征通道，因此拼接宽度随 acam 开关变化
        in3 = 256 + (256 if self.use_acam else c3)
        self.merge3 = nn.Conv2d(in3, 256, 3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(256)
        self.ddbe3 = DDBEv2(256)
        # 28²：merge → 192 → DDBE
        in2 = 256 + (256 if self.use_acam else c2)
        self.merge2 = nn.Conv2d(in2, 192, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(192)
        self.ddbe2 = DDBEv2(192)
        # 56²：merge → 128 → DDBE
        in1 = 192 + (192 if self.use_acam else c1)
        self.merge1 = nn.Conv2d(in1, 128, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(128)
        self.ddbe1 = DDBEv2(128)

        # 112²/128 → 224² 两级卷积后出 logits
        self.conv_h1 = nn.Conv2d(128, 64, 3, padding=1, bias=False)
        self.bn_h1 = nn.BatchNorm2d(64)
        self.conv_h2 = nn.Conv2d(64, 32, 3, padding=1, bias=False)
        self.bn_h2 = nn.BatchNorm2d(32)
        self.head = nn.Conv2d(32, num_classes, 1)

    @staticmethod
    def _up(x, ref):
        return F.interpolate(x, size=ref.shape[-2:], mode='bilinear', align_corners=False)

    def _merge(self, conv, bn, d, s):
        return F.relu(bn(conv(torch.cat([d, s], dim=1))), inplace=True)

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        f1, f2, f3, f4 = self.encoder(x)          # 56²/64, 28²/128, 14²/320, 7²/512
        d = self._up(self.proj4(f4), f3)          # 14²/256
        s = self.acam3(f3, d) if self.use_acam else f3
        d = self.ddbe3(self._merge(self.merge3, self.bn3, d, s))   # 14²/256
        d = self._up(d, f2)                       # 28²/256
        s = self.acam2(f2, d) if self.use_acam else f2
        d = self.ddbe2(self._merge(self.merge2, self.bn2, d, s))   # 28²/192
        d = self._up(d, f1)                       # 56²/192
        s = self.acam1(f1, d) if self.use_acam else f1
        d = self.ddbe1(self._merge(self.merge1, self.bn1, d, s))   # 56²/128
        d = F.relu(self.bn_h1(self.conv_h1(d)), inplace=True)
        d = F.interpolate(d, size=x.shape[-2:], mode='bilinear', align_corners=False)
        d = F.relu(self.bn_h2(self.conv_h2(d)), inplace=True)
        return self.head(d)

    def load_from(self, weights=None):
        # 预训练由 timm 在构造时完成，这里保留空实现以对齐 train.py 的调用约定
        return
