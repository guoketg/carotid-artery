"""不确定性门控特征细化（CCFR 不确定性门的单变量移植，2026-12-07）。

来源：ESWA-D-25-34301 的 Stage-1 UncertaintyGate（networks/ccfr.py 的 UncertaintyGate）：
    g = clamp(0.5·Pc(1−Pc) + 0.5·E, min=m_floor)
    Fg = g ⊙ local(feat) + (1−g) ⊙ global_mean(local(feat))
高不确定处保留局部细节，高置信处换成全局统计。

本移植只保留这条混合律，做两处适配（都是为了能单变量叠在现有宿主上）：
  ① 输出通道保持 C（CCFR 是压到 32 供 flow 条件拼接），并改成残差零初始化：
       x' = x + W_res(Fg)，初值 x' ≡ x，未训练时与宿主逐位一致；
  ② E 不再来自独立的边缘预测支，改用原图 Sobel 梯度幅值（逐图归一化）。
     本仓库宿主没有边缘分支，Sobel 是不引入新参数的等价「边缘强度」代理。

注意：掩码 g 在 forward 内 detach，只作空间权重，不把预测头的梯度反传进门，
避免「门看自己的输出」形成二阶自指。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class UncFeatureGate(nn.Module):
    def __init__(self, channels, edge_w=0.5, m_floor=0.1):
        super().__init__()
        self.edge_w = float(edge_w)
        self.m_floor = float(m_floor)
        # 局部支：深度可分离 3×3 + BN + SiLU，再 1×1 混通道（同 CCFR 的 local 支）
        self.local = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 1, bias=True),
        )
        # 残差改写核：零初始化 → 恒等起步（与 FGR/DDBE 同一纪律）
        self.res = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.res.weight)
        nn.init.zeros_(self.res.bias)
        # 固定 Sobel 核，随模块迁移设备；不参与训练
        kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
        ky = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]])
        self.register_buffer('kx', kx.view(1, 1, 3, 3), persistent=False)
        self.register_buffer('ky', ky.view(1, 1, 3, 3), persistent=False)

    def edge_map(self, image):
        """原图 Sobel 梯度幅值，按图归一化到 [0,1]（多通道取均值）。"""
        if image.shape[1] > 1:
            image = image.mean(dim=1, keepdim=True)
        gx = F.conv2d(image, self.kx, padding=1)
        gy = F.conv2d(image, self.ky, padding=1)
        e = (gx * gx + gy * gy).sqrt()
        return e / (e.amax(dim=(2, 3), keepdim=True) + 1e-6)

    def forward(self, x, prob, image):
        u = 4.0 * prob * (1.0 - prob)                       # (B,1,H,W) ∈ [0,1]
        e = self.edge_map(image)
        if e.shape[-2:] != u.shape[-2:]:
            e = F.interpolate(e, size=u.shape[-2:], mode="bilinear", align_corners=False)
        g = ((1.0 - self.edge_w) * u + self.edge_w * e).clamp(min=self.m_floor).detach()
        if g.shape[-2:] != x.shape[-2:]:
            g = F.interpolate(g, size=x.shape[-2:], mode="bilinear", align_corners=False)
        fl = self.local(x)
        fg = fl.mean(dim=(2, 3), keepdim=True).expand_as(fl)
        return x + self.res(g * fl + (1.0 - g) * fg)
