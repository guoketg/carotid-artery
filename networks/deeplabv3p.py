# coding=utf-8
"""DeepLabv3+（Chen et al. 2018）文献复现，ResNet50 主干 + ASPP + 低级特征融合。

与 torchvision 的 DeepLabV3 的区别：多了论文的 + 解码器——
- 主干 layer1 输出（stride 4，256 通道）经 1×1 卷积压到 48 通道；
- ASPP 输出（stride 16，256 通道）上采样 4 倍后与低级特征 concat；
- 3×3 卷积（256）+ 1×1 分类器，再上采样回输入尺寸。

主干配置按论文：ResNet50 + ImageNet 预训练，output stride 16
（`replace_stride_with_dilation=[False, False, True]`），ASPP 膨胀率 6/12/18。
单通道超声输入时，stem 第一层卷积用预训练 RGB 权重在通道维求均值初始化。

预训练权重大约 100MB，下载失败时捕获异常、回退随机主干并打印 warning。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50
from torchvision.models.segmentation.deeplabv3 import ASPP


class DeepLabV3Plus(nn.Module):
    """DeepLabv3+ 单输入单输出：输入 (B,1,H,W) → logits (B,num_classes,H,W)。"""

    def __init__(self, in_channels=1, num_classes=2, pretrained=True,
                 output_stride=16):
        super().__init__()
        got_pretrained = bool(pretrained)
        os_ = int(output_stride)
        dil = [False, False, True] if os_ == 16 else [False, True, True]
        try:
            weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            bb = resnet50(weights=weights, replace_stride_with_dilation=dil)
        except Exception as exc:  # 预训练权重下载失败：回退随机主干，不中断训练
            if not pretrained:
                raise
            print("[deeplabv3p] WARNING: ImageNet 主干权重加载失败（%r），"
                  "回退到随机初始化" % (exc,))
            bb = resnet50(weights=None, replace_stride_with_dilation=dil)
            got_pretrained = False

        # 单通道 stem：均值化复制预训练 RGB conv1 权重
        old_conv1 = bb.conv1
        new_conv1 = nn.Conv2d(in_channels, old_conv1.out_channels,
                              kernel_size=7, stride=2, padding=3, bias=False)
        if got_pretrained:
            w = old_conv1.weight.data.mean(dim=1, keepdim=True)
            if in_channels != 1:
                w = w.repeat(1, in_channels, 1, 1)
            new_conv1.weight.data.copy_(w)
        bb.conv1 = new_conv1

        self.stem = nn.Sequential(bb.conv1, bb.bn1, bb.relu, bb.maxpool)
        self.layer1 = bb.layer1      # stride 4，256 通道，低级特征
        self.layer2 = bb.layer2
        self.layer3 = bb.layer3
        self.layer4 = bb.layer4      # stride 16，2048 通道

        self.aspp = ASPP(2048, atrous_rates=(6, 12, 18), out_channels=256)
        self.low_proj = nn.Sequential(
            nn.Conv2d(256, 48, kernel_size=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(256 + 48, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, num_classes, kernel_size=1),
        )

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        h = self.stem(x)
        low = self.layer1(h)                 # B,256,56,56
        h = self.layer2(low)                 # B,512,28,28
        h = self.layer3(h)                   # B,1024,14,14
        h = self.layer4(h)                   # B,2048,14,14
        a = self.aspp(h)                     # B,256,14,14
        a = F.interpolate(a, size=low.shape[-2:], mode="bilinear", align_corners=False)
        d = self.decoder(torch.cat([a, self.low_proj(low)], dim=1))
        return F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False)

    def load_from(self, weights):
        """train.py 统一调用的预训练加载入口；主干权重已在构造时载入，直接跳过。"""
        return
