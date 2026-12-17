import math

def pjoin(*args):
    """拼接 npz 权重键名，固定用正斜杠（Windows 下 os.path.join 会生成反斜杠，导致 KeyError）"""
    return "/".join(args)
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from networks.fcanet import MultiSpectralAttentionLayer


def np2th(weights, conv=False):
    """Possibly convert HWIO to OIHW.
    
    把 NumPy 权重数组转成 PyTorch 张量，
    并按需把卷积核的维度从 HWIO 改成 OIHW。
    
    """

    if conv:
        weights = weights.transpose([3, 2, 0, 1])
    return torch.from_numpy(weights)


class StdConv2d(nn.Conv2d):

    def forward(self, x):
        w = self.weight
        v, m = torch.var_mean(w, dim=[1, 2, 3], keepdim=True, unbiased=False)
        w = (w - m) / torch.sqrt(v + 1e-5)
        return F.conv2d(x, w, self.bias, self.stride, self.padding,
                        self.dilation, self.groups)


def conv3x3(cin, cout, stride=1, groups=1, bias=False):
    return StdConv2d(cin, cout, kernel_size=3, stride=stride,
                     padding=1, bias=bias, groups=groups)


def conv1x1(cin, cout, stride=1, bias=False):
    return StdConv2d(cin, cout, kernel_size=1, stride=stride,
                     padding=0, bias=bias)


class PreActBottleneck(nn.Module):
    """Pre-activation (v2) bottleneck block.
    """

    def __init__(self, cin, cout=None, cmid=None, stride=1, fcanet=False):
        super().__init__()
        cout = cout or cin
        cmid = cmid or cout//4

        self.gn1 = nn.GroupNorm(32, cmid, eps=1e-6)
        self.conv1 = conv1x1(cin, cmid, bias=False)
        self.gn2 = nn.GroupNorm(32, cmid, eps=1e-6)
        self.conv2 = conv3x3(cmid, cmid, stride, bias=False)  # Original code has it on conv1!!
        self.gn3 = nn.GroupNorm(32, cout, eps=1e-6)
        self.conv3 = conv1x1(cmid, cout, bias=False)
        self.relu = nn.ReLU(inplace=True)
        # FcaNet（ICCV 2021）：在残差相加前对 conv3 输出做多谱通道注意力（同 SENet 位置）
        self.fcanet = bool(fcanet)
        if self.fcanet:
            self.fca = MultiSpectralAttentionLayer(cout, dct_h=7, dct_w=7, reduction=16)

        if (stride != 1 or cin != cout):
            # Projection also with pre-activation according to paper.
            self.downsample = conv1x1(cin, cout, stride, bias=False)
            self.gn_proj = nn.GroupNorm(cout, cout)

    def forward(self, x):

        # Residual branch
        residual = x
        if hasattr(self, 'downsample'):
            residual = self.downsample(x)
            residual = self.gn_proj(residual)

        # Unit's branch
        y = self.relu(self.gn1(self.conv1(x)))
        y = self.relu(self.gn2(self.conv2(y)))
        y = self.gn3(self.conv3(y))
        if self.fcanet:
            y = self.fca(y)

        y = self.relu(residual + y)
        return y

    def load_from(self, weights, n_block, n_unit):
        conv1_weight = np2th(weights[pjoin(n_block, n_unit, "conv1/kernel")], conv=True)
        conv2_weight = np2th(weights[pjoin(n_block, n_unit, "conv2/kernel")], conv=True)
        conv3_weight = np2th(weights[pjoin(n_block, n_unit, "conv3/kernel")], conv=True)

        gn1_weight = np2th(weights[pjoin(n_block, n_unit, "gn1/scale")])
        gn1_bias = np2th(weights[pjoin(n_block, n_unit, "gn1/bias")])

        gn2_weight = np2th(weights[pjoin(n_block, n_unit, "gn2/scale")])
        gn2_bias = np2th(weights[pjoin(n_block, n_unit, "gn2/bias")])

        gn3_weight = np2th(weights[pjoin(n_block, n_unit, "gn3/scale")])
        gn3_bias = np2th(weights[pjoin(n_block, n_unit, "gn3/bias")])

        self.conv1.weight.copy_(conv1_weight)
        self.conv2.weight.copy_(conv2_weight)
        self.conv3.weight.copy_(conv3_weight)

        self.gn1.weight.copy_(gn1_weight.view(-1))
        self.gn1.bias.copy_(gn1_bias.view(-1))

        self.gn2.weight.copy_(gn2_weight.view(-1))
        self.gn2.bias.copy_(gn2_bias.view(-1))

        self.gn3.weight.copy_(gn3_weight.view(-1))
        self.gn3.bias.copy_(gn3_bias.view(-1))

        if hasattr(self, 'downsample'):
            proj_conv_weight = np2th(weights[pjoin(n_block, n_unit, "conv_proj/kernel")], conv=True)
            proj_gn_weight = np2th(weights[pjoin(n_block, n_unit, "gn_proj/scale")])
            proj_gn_bias = np2th(weights[pjoin(n_block, n_unit, "gn_proj/bias")])

            self.downsample.weight.copy_(proj_conv_weight)
            self.gn_proj.weight.copy_(proj_gn_weight.view(-1))
            self.gn_proj.bias.copy_(proj_gn_bias.view(-1))

class ResNetV2(nn.Module):
    """Implementation of Pre-activation (v2) ResNet mode."""

    def __init__(self, block_units, width_factor, in_channels=3, fcanet=False):
        super().__init__()
        self.fcanet = bool(fcanet)
        width = int(64 * width_factor)
        self.width = width
        self.in_channels = in_channels

        self.root = nn.Sequential(OrderedDict([
            ('conv', StdConv2d(in_channels, width, kernel_size=7, stride=2, bias=False, padding=3)),
            ('gn', nn.GroupNorm(32, width, eps=1e-6)),
            ('relu', nn.ReLU(inplace=True)),
            # ('pool', nn.MaxPool2d(kernel_size=3, stride=2, padding=0))
        ]))

        self.body = nn.Sequential(OrderedDict([
            ('block1', nn.Sequential(OrderedDict(
                [('unit1', PreActBottleneck(cin=width, cout=width*4, cmid=width, fcanet=self.fcanet))] +
                [(f'unit{i:d}', PreActBottleneck(cin=width*4, cout=width*4, cmid=width, fcanet=self.fcanet)) for i in range(2, block_units[0] + 1)],
                ))),
            ('block2', nn.Sequential(OrderedDict(
                [('unit1', PreActBottleneck(cin=width*4, cout=width*8, cmid=width*2, stride=2, fcanet=self.fcanet))] +
                [(f'unit{i:d}', PreActBottleneck(cin=width*8, cout=width*8, cmid=width*2, fcanet=self.fcanet)) for i in range(2, block_units[1] + 1)],
                ))),
            ('block3', nn.Sequential(OrderedDict(
                [('unit1', PreActBottleneck(cin=width*8, cout=width*16, cmid=width*4, stride=2, fcanet=self.fcanet))] +
                [(f'unit{i:d}', PreActBottleneck(cin=width*16, cout=width*16, cmid=width*4, fcanet=self.fcanet)) for i in range(2, block_units[2] + 1)],
                ))),
        ]))

    def forward(self, x):
        features = []
        b, c, in_size, _ = x.size()
        # --r50_fdf（2026-11-09 规划）：FDFUNet 模块渐进挂在 R50 四个 stage 输出
        # （root 112²/64 → block1 55²/256 → block2 28²/512 → block3 14²/1024），
        # 外加不替换、预训练权重不动；模块由 VisionTransformer 在基础权重建完后挂载
        # （同 seed 基础权重与不挂的版本逐位对齐）。
        # DRDAC 走残差（x + drdac(x)，fuse 零初始化 → 恒等起步）：TF32 下让 x 过
        # pass-through conv（eye 初始化）会被激活舍入破坏逐位恒等，残差 + 零支路精确。
        # FEM 论文口径 inline（非恒等，A2/A3 Δ≠0 属预期）。
        drdac = getattr(self, 'fdf_drdac', None)
        fem = getattr(self, 'fdf_fem', None)
        # --fgr --fgr_pos enc（2026-11-14）：FGR 挂编码器四级主链（inline 改写，
        # 改写后的特征继续下采样并作为 skip；fuse 零初始化 → 恒等起步）。
        # 位置同 FEM：block1 的 padding hack 之前（module 看 55² 真实特征）。
        fgr = getattr(self, 'fgr_enc', None)
        # --brp（2026-11-18）：编码器分带重投影，按 stage 号 1..4 取模（只建被选中的级，
        # 未选中的级返回 x 原样）。改写保形，可继续下采样、也可直接当 skip。
        brp = getattr(self, 'brp_enc', None)
        x = self.root(x)
        if drdac is not None:
            x = x + drdac[0](x)
        if fem is not None:
            x = fem[0](x)
        if fgr is not None:
            x = fgr[0](x)
        if brp is not None:
            x = brp(1, x)
        features.append(x)
        x = nn.MaxPool2d(kernel_size=3, stride=2, padding=0)(x)
        for i in range(len(self.body)-1):
            x = self.body[i](x)
            if drdac is not None:
                x = x + drdac[i + 1](x)
            if fem is not None:
                x = fem[i + 1](x)
            if fgr is not None:
                x = fgr[i + 1](x)
            if brp is not None:
                x = brp(i + 2, x)
            right_size = int(in_size / 4 / (i+1))
            if x.size()[2] != right_size:
                pad = right_size - x.size()[2]
                assert pad < 3 and pad > 0, "x {} should {}".format(x.size(), right_size)
                feat = torch.zeros((b, x.size()[1], right_size, right_size), device=x.device)
                feat[:, :, 0:x.size()[2], 0:x.size()[3]] = x[:]
            else:
                feat = x
            features.append(feat)
        x = self.body[-1](x)
        if drdac is not None:
            x = x + drdac[3](x)
        if fem is not None:
            x = fem[3](x)
        if fgr is not None:
            x = fgr[3](x)
        if brp is not None:
            x = brp(4, x)
        return x, features[::-1]
