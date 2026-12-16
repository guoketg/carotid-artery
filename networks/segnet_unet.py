"""SegNet-U-Net 复现：SegNet 的 VGG16-BN 编码器 + U-Net 式跳连解码器。

编码器为 torchvision 的 VGG16-BN（ImageNet 预训练），取 pool1~pool5 的输出
（112²/64、56²/128、28²/256、14²/512、7²/512）作为五级特征；解码器逐级 2× 上采样，
与同级 skip 拼接后接 3×3 卷积，最后再上采样到 224² 出 logits。

与原 SegNet 的差别：SegNet 用 max-unpooling + 记录的池化索引，这里用双线性上采样
+ 卷积（即 U-Net 式解码器），故命名 SegNet-U-Net；编码器权重来自 ImageNet，
第一层 3 通道卷积按通道求和适配单通道超声输入。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _vgg16bn_features(pretrained=True):
    from torchvision.models import vgg16_bn, VGG16_BN_Weights
    weights = VGG16_BN_Weights.IMAGENET1K_V1 if pretrained else None
    return vgg16_bn(weights=weights).features


def _adapt_first_conv(conv, in_channels):
    """把 3 通道首层卷积适配成 in_channels：预训练权重按通道求和（单通道）或截断。"""
    w = conv.weight.data
    if in_channels == 1:
        w = w.sum(dim=1, keepdim=True)
    elif in_channels < w.shape[1]:
        w = w[:, :in_channels]
    new = nn.Conv2d(in_channels, conv.out_channels, kernel_size=conv.kernel_size,
                    stride=conv.stride, padding=conv.padding, bias=conv.bias is not None)
    new.weight.data = w.clone()
    if conv.bias is not None:
        new.bias.data = conv.bias.data.clone()
    return new


class UpBlock(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        if skip is not None:
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.body(x)


class SegNetUNet(nn.Module):
    """VGG16-BN 编码（pool1~pool5）+ U-Net 解码，输入 (B,1,224,224)。"""

    def __init__(self, in_channels=1, num_classes=2, pretrained=True):
        super().__init__()
        feats = _vgg16bn_features(pretrained)
        feats[0] = _adapt_first_conv(feats[0], in_channels)
        # VGG16-BN 的池化层索引：6 / 13 / 23 / 33 / 43
        self.enc1 = feats[0:7]     # 112²/64
        self.enc2 = feats[7:14]    # 56²/128
        self.enc3 = feats[14:24]   # 28²/256
        self.enc4 = feats[24:34]   # 14²/512
        self.enc5 = feats[34:44]   # 7²/512
        self.up4 = UpBlock(512, 512, 512)   # 14²
        self.up3 = UpBlock(512, 256, 256)   # 28²
        self.up2 = UpBlock(256, 128, 128)   # 56²
        self.up1 = UpBlock(128, 64, 64)     # 112²
        self.up0 = UpBlock(64, 0, 64)       # 224²
        self.head = nn.Conv2d(64, num_classes, 1)

    def forward(self, x):
        s1 = self.enc1(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)
        b = self.enc5(s4)
        d = self.up4(b, s4)
        d = self.up3(d, s3)
        d = self.up2(d, s2)
        d = self.up1(d, s1)
        d = self.up0(d)
        return self.head(d)
