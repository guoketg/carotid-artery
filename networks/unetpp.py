# coding=utf-8
"""UNet++（Zhou et al. 2018）嵌套密集跳连复现。

结构：5 个尺度（224/112/56/28/14），通道 base_channel×[1,2,4,8,16]；
X^{i,0} 为下采样主干（MaxPool + 双卷积），
X^{i,j} = 双卷积(concat(X^{i,0..j-1}, 上采样(X^{i+1,j-1})))。
上采样为双线性插值 + 3×3 卷积（与 PlainUNet 的 `_PlainUp` 同风格），
卷积块为 Conv-BN-ReLU 双卷积。

偏离说明：本文件只返回最终 X^{0,4} 经 1×1 卷积得到的 logits，
未接论文的深度监督（训练框架只接收单输出）。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _DoubleConv(nn.Module):
    """双卷积块：Conv3×3 + BN + ReLU，连续两次。"""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class _Up(nn.Module):
    """双线性插值到目标尺寸 + 3×3 卷积（通道 in_ch → out_ch）。"""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, size):
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        return self.conv(x)


class UNetPP(nn.Module):
    """UNet++ 主干，单输入单输出：输入 (B,1,H,W) → logits (B,num_classes,H,W)。"""

    def __init__(self, in_channels=1, num_classes=2, base_channel=32, ds=False):
        super().__init__()
        self.in_channels = int(in_channels)
        self.base_channel = int(base_channel)
        self.ds = bool(ds)
        chs = [self.base_channel * m for m in (1, 2, 4, 8, 16)]

        # X^{0,0}：输入双卷积
        self.stem = _DoubleConv(in_channels, chs[0])
        # X^{i,0}（i>=1）：MaxPool + 双卷积
        self.downs = nn.ModuleList([
            nn.Sequential(nn.MaxPool2d(2), _DoubleConv(chs[i - 1], chs[i]))
            for i in range(1, 5)
        ])
        # 嵌套节点 X^{i,j}（j>=1）：同级 j 个前序特征 + 下一级上采样 → 双卷积
        self.nodes = nn.ModuleDict()
        for j in range(1, 5):
            for i in range(0, 5 - j):
                self.nodes["%d_%d" % (i, j)] = nn.ModuleDict({
                    "up": _Up(chs[i + 1], chs[i]),
                    "conv": _DoubleConv(chs[i] * (j + 1), chs[i]),
                })
        self.head = nn.Conv2d(chs[0], num_classes, 1)
        # 论文的深度监督：对 X^{0,1..3} 各加 1×1 分类头
        self.aux_heads = nn.ModuleList(
            [nn.Conv2d(chs[0], num_classes, 1) for _ in range(3)]) if self.ds else None

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        feats = {}
        feats[(0, 0)] = self.stem(x)
        for i in range(1, 5):
            feats[(i, 0)] = self.downs[i - 1](feats[(i - 1, 0)])
        for j in range(1, 5):
            for i in range(0, 5 - j):
                same = [feats[(i, k)] for k in range(j)]
                up = self.nodes["%d_%d" % (i, j)]["up"](
                    feats[(i + 1, j - 1)], same[0].shape[-2:])
                feats[(i, j)] = self.nodes["%d_%d" % (i, j)]["conv"](
                    torch.cat(same + [up], dim=1))
        out = self.head(feats[(0, 4)])
        if not self.ds:
            return out
        aux = [(self.aux_heads[j - 1](feats[(0, j)]), w)
               for j, w in ((1, 0.4), (2, 0.3), (3, 0.2))]
        return {'out': out, 'aux': aux}

    def load_from(self, weights):
        """train.py 统一调用的预训练加载入口；UNet++ 从零训练，直接跳过。"""
        return
