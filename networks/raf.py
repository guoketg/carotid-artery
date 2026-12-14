"""区域权重特征融合（Region-Aware Fusion，2026-12-11 按用户提供的结构图落地）。

结构图的数据流与本文宿主的对应关系（Standard U-Net，--arch unet --unet_style plain）：

    Segmentation Decoder ──<s1,s2,s3>── Convolution ── Down-sampling ── Softmax
         （解码器三级特征）                （1×1 统一通道）    （池化到公共网格）（沿三支 softmax）
    Region weight ──⊙── Feature Map of Encoder (M) ──> Region feature map ──α_i──> ⊕ ──> Fusion feature map

具体取值：
  s1,s2,s3 = 解码器 112²/64、56²/128、28²/256 三级输出（d2/d3/d4），
             与图中「三张由大到小的特征图」一致；
  M        = 编码器 stem 的 224²/32 特征（x1），图中 M 比权重图大，故权重上采样回 224²；
  权重归一 = 三支逐像素 softmax，和恒为 1（图中 "Softmax"）；
  α_i      = 三个可学习标量（初值 1/3），对应图中的 α1/α2/α3；
  输出     = 1×1 卷积（零初始化）残差加回末级解码特征 d1，未训练时与不挂载逐位一致。

与已有 FGR/DDBE 的区别：这里不做任何频带分解，只在「多尺度解码特征」之间做
逐像素竞争性加权（谁负责这个像素），再由编码器特征给内容定位，属于低频、
大尺度的形状/面积层信息，符合本项目「低频可靠、细节边界不可靠」的实测结论。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class RegionAwareFusion(nn.Module):
    """三支解码特征 → 区域权重 → ⊙编码器特征 → α 加权融合 → 残差回写。"""

    def __init__(self, s_chs=(64, 128, 256), m_ch=32, c=32, pool=28, out_ch=32):
        super().__init__()
        self.pool = int(pool)
        self.c = int(c)
        # "Convolution"：三支各自 1×1 统一到 C 通道
        self.proj = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(int(ci), self.c, 1, bias=False),
                nn.BatchNorm2d(self.c),
                nn.ReLU(inplace=True),
            ) for ci in s_chs])
        # 编码器特征 M 的通道对齐（1×1，保留原始内容）
        self.m_proj = nn.Sequential(
            nn.Conv2d(int(m_ch), self.c, 1, bias=False),
            nn.BatchNorm2d(self.c),
            nn.ReLU(inplace=True),
        )
        # 每支压成单通道显著图（"Convolution" 的第二段），三支竞争才有 softmax 的意义
        self.sal = nn.ModuleList([nn.Conv2d(self.c, 1, 1) for _ in range(3)])
        # "Region feature map"：权重 ⊙ M 之后的三次 3×3 卷积
        self.region = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.c, self.c, 3, padding=1, bias=False),
                nn.BatchNorm2d(self.c),
                nn.ReLU(inplace=True),
            ) for _ in range(3)])
        # α1/α2/α3：可学习标量，初值 1/3（等权起步）
        self.alpha = nn.Parameter(torch.full((3,), 1.0 / 3.0))
        # "Fusion feature map" → 残差回写：零初始化恒等起步
        self.out = nn.Conv2d(self.c, int(out_ch), 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def region_weight(self, s_list):
        """三支 → 逐像素 softmax 区域权重 (B,3,h,w)，和恒为 1。"""
        feats = [p(s) for p, s in zip(self.proj, s_list)]
        feats = [F.adaptive_avg_pool2d(t, self.pool) for t in feats]
        logits = torch.cat([sal(t) for sal, t in zip(self.sal, feats)], dim=1)   # (B,3,h,w)
        return torch.softmax(logits, dim=1)

    def forward(self, s_list, m, base):
        w = self.region_weight(s_list)                      # Region weight
        if w.shape[-2:] != m.shape[-2:]:
            w = F.interpolate(w, size=m.shape[-2:], mode="bilinear", align_corners=False)
        mf = self.m_proj(m)
        fused = self.alpha[0] * self.region[0](w[:, 0:1] * mf)
        for i in range(1, 3):
            fused = fused + self.alpha[i] * self.region[i](w[:, i:i + 1] * mf)
        return base + self.out(fused)
