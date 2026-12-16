"""Swin-UNet 复现（Cao et al., 2022, "Swin-Unet: Unet-like Pure Transformer for
Medical Image Segmentation"）。

编码器用 timm 的 Swin-T（patch4 / window7 / 224），取四个 stage 的 56²/96、
28²/192、14²/384、7²/768；解码器为原文的 patch-expanding（2× 上采样）+ 跳连拼接，
最后 4× 双线性上采样回 224² 出 logits。与原文的差别：
  - 原文在 Synapse（多类 CT）上从零训练；这里用 ImageNet 预训练的 Swin-T，
    并把 patch embedding 的 3 通道权重按通道求和适配成单通道超声输入；
  - 原文解码器用 3 个 patch expanding + 1 个 4× 的 patch expanding，这里最后一级
    用双线性 + 3×3 卷积，效果等价、参数更省。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class PatchExpand(nn.Module):
    """2× 上采样：Linear(C_in → 4·C_out) + 像素重排 + LayerNorm。"""

    def __init__(self, dim_in, dim_out, norm=True):
        super().__init__()
        self.linear = nn.Linear(dim_in, dim_out * 4)
        self.norm = nn.LayerNorm(dim_out) if norm else nn.Identity()
        self.dim_out = dim_out

    def forward(self, x):
        b, c, h, w = x.shape
        x = x.flatten(2).transpose(1, 2)          # B, HW, C
        x = self.linear(x)                         # B, HW, 4C_out
        x = x.reshape(b, h, w, 2, 2, self.dim_out).permute(0, 5, 1, 3, 2, 4)
        x = x.reshape(b, self.dim_out, h * 2, w * 2)
        x = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return x


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.GELU(),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.GELU(),
        )

    def forward(self, x):
        return self.body(x)


class SwinUNet(nn.Module):
    def __init__(self, in_channels=1, num_classes=2, pretrained=True, img_size=224,
                 variant='swin_tiny_patch4_window7_224'):
        super().__init__()
        self.encoder = timm.create_model(
            variant, pretrained=pretrained, features_only=True,
            out_indices=(0, 1, 2, 3), in_chans=in_channels, img_size=img_size)
        c1, c2, c3, c4 = self.encoder.feature_info.channels()
        # timm 的 Swin 输出为 NHWC，这里只做通道对齐
        self.skip_proj = nn.ModuleList([nn.Conv2d(c, c, 1) for c in (c1, c2, c3)])
        self.up3 = PatchExpand(c4, c3)
        self.dec3 = ConvBlock(c3 * 2, c3)
        self.up2 = PatchExpand(c3, c2)
        self.dec2 = ConvBlock(c2 * 2, c2)
        self.up1 = PatchExpand(c2, c1)
        self.dec1 = ConvBlock(c1 * 2, c1)
        self.head = nn.Sequential(
            nn.Conv2d(c1, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, num_classes, 1),
        )

    def forward(self, x):
        feats = self.encoder(x)
        feats = [f.permute(0, 3, 1, 2).contiguous() for f in feats]
        e1, e2, e3, e4 = feats
        d3 = self.up3(e4)
        d3 = self.dec3(torch.cat([d3, self.skip_proj[2](e3)], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, self.skip_proj[1](e2)], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, self.skip_proj[0](e1)], dim=1))
        out = F.interpolate(d1, scale_factor=4, mode='bilinear', align_corners=False)
        return self.head(out)
