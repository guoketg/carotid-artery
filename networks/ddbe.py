"""BDFR-Net 式 DDBE：双域解耦三分支特征融合（单级，挂 TransUNet 解码器某一级输出）。

出处（教师指定论文）：docs/paper-reading.md「BDFR-Net」一节 / pdf\\3612 Submission.pdf。

结构（与论文对齐，残差与零初始化为工程选择）：
    ECA 抑斑点
    ├─ HF 支：2D-DWT 取 LH/HL/HH → concat(3C) → 1×1 → 3×3+BN → 转置卷积上采样 → 通道注意力
    ├─ LF 支：LL → 5×5+BN → 双线性上采样 → 通道注意力
    └─ CTX 支：7×7+BN → 自门控（sigmoid 门乘回）
    → concat(3C) → 1×1（**零初始化**）→ CBAM → 残差加回输入

零初始化只放一处（最后的 1×1）：初始时整支路恒等，logits 与不挂 DDBE 的基线逐位相等，
同 seed 可直接做等价性冒烟（status.md 3.3「一条链上只能有一个零」）。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .wavelet import _HAAR
from .lap import laplacian_full_channels


def dwt_haar(x):
    """多通道 1 级 Haar DWT：(B,C,H,W) → (ll, lh, hl, hh)，各 (B,C,H/2,W/2)，无参数。

    wavelet.haar_dwt 只支持单通道，这里按通道分组做 depthwise 2×2 卷积：
    groups=C 时输出通道排布为 [ch0 的 4 个子带, ch1 的 4 个子带, ...]。
    H/W 需为偶数——解码器四级输出分辨率 28/56/112/224 均满足。
    """
    B, C, H, W = x.shape
    w = _HAAR.to(device=x.device, dtype=x.dtype).view(4, 1, 2, 2).repeat(C, 1, 1, 1)
    bands = F.conv2d(x, w, stride=2, groups=C)               # (B, 4C, H/2, W/2)
    bands = bands.view(B, C, 4, H // 2, W // 2).permute(0, 2, 1, 3, 4)
    return bands[:, 0], bands[:, 1], bands[:, 2], bands[:, 3]


class ECA(nn.Module):
    """1D 卷积通道注意力（Woo et al.），先于三分支抑制斑点。"""

    def __init__(self, k=3):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = x.mean(dim=(2, 3)).unsqueeze(1)                   # (B,1,C)
        y = self.sigmoid(self.conv(y)).squeeze(1)              # (B,C)
        return x * y.unsqueeze(-1).unsqueeze(-1)


class ChannelAttention(nn.Module):
    """SE 式通道注意力，HF/LF 支上采样之后使用（论文只写「通道注意力」，取 SE）。"""

    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.Conv1d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = torch.stack([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=2)  # (B,C,2)
        y = self.sigmoid(self.fc(y).mean(dim=2))                          # (B,C)
        return x * y.unsqueeze(-1).unsqueeze(-1)


class CBAM(nn.Module):
    """通道 + 空间注意力（Woo et al.），三分支融合后的最后一步。"""

    def __init__(self, channels, reduction=8, kernel=7):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Conv1d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, 1, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=kernel, padding=kernel // 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = torch.stack([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=2)  # (B,C,2)
        y = self.sigmoid(self.mlp(y).mean(dim=2))                          # (B,C)
        x = x * y.unsqueeze(-1).unsqueeze(-1)                              # 通道
        s = torch.cat([x.mean(dim=1, keepdim=True),
                       x.amax(dim=1, keepdim=True)], dim=1)        # (B,2,H,W)
        return x * self.sigmoid(self.spatial(s))                   # 空间


class DDBE(nn.Module):
    """双域解耦三分支：输入输出同形 (B,C,H,W)，H/W 为偶数。

    band_gate（可选，跨位置耦合用）：来自编码器同级 FGR 的逐通道谱门 (B,2C,1,1)，
    前 C 列乘 HF 支、后 C 列乘 LF 支，CTX 支不受影响。这是**零参数**的调制接口——
    接口本身不新建任何张量参数，三支卷积与融合权重完全不变，所以「同点串联」与
    「跨位置耦合」两臂的参数量逐位一致，可直接成对比较。band_gate=None（默认）时
    前向与本改动之前逐位相同，历史快照不受影响。
    """

    def __init__(self, channels, hf_op='haar', nolf=False):
        super().__init__()
        if hf_op not in ('haar', 'none', 'plain', 'lapf'):
            raise ValueError('unknown hf_op: %r' % (hf_op,))
        self.hf_op = hf_op
        # nolf（2026-11-24）：整条 LF 支不建，fuse 由 3C 改 2C，与 --dec_wrmm_nolf 同口径
        self.nolf = bool(nolf)
        # lapf（2026-11-24）：HF 支只过一次全分辨率拉普拉斯卷积——不分解、不上采样回填。
        # 该模式下 LF 支必然缺席（LL 是半分辨率的，要融回来就得插值），强制 nolf=True。
        self.full_res = hf_op == 'lapf'
        if self.full_res and not self.nolf:
            raise ValueError('hf_op=lapf 要求 nolf=True（全分辨率 lap 无子带，LF 支无从谈起）')
        C = channels
        self.eca = ECA()
        # HF 支（lapf 时 1×1 吃 C 通道的全分辨率幅值，否则吃 3C 子带）
        self.hf_in = nn.Conv2d(C if self.full_res else 3 * C, C, 1)
        self.hf_conv = nn.Conv2d(C, C, 3, padding=1, bias=False)
        self.hf_bn = nn.BatchNorm2d(C)
        if not self.full_res:
            self.hf_up = nn.ConvTranspose2d(C, C, kernel_size=4, stride=2, padding=1)
        self.hf_ca = ChannelAttention(C)
        # LF 支（nolf 时 lf_in / lf_bn / lf_ca 三个子模块都不创建）
        if not self.nolf:
            self.lf_in = nn.Conv2d(C, C, 5, padding=2, bias=False)
            self.lf_bn = nn.BatchNorm2d(C)
            self.lf_ca = ChannelAttention(C)
        # CTX 支
        self.ctx_conv = nn.Conv2d(C, C, 7, padding=3, bias=False)
        self.ctx_bn = nn.BatchNorm2d(C)
        self.ctx_gate = nn.Conv2d(C, C, 1)
        # 融合（唯一零初始化点）
        self.fuse = nn.Conv2d((2 if self.nolf else 3) * C, C, 1)
        self.cbam = CBAM(C)
        nn.init.zeros_(self.fuse.weight)
        nn.init.zeros_(self.fuse.bias)

    @staticmethod
    def _band_gate(hf, lf, band_gate):
        """把外部门控乘到频带支上（门为 None 时原样返回，零参数）"""
        if band_gate is None:
            return hf, lf
        w_hf, w_lf = band_gate.chunk(2, dim=1)
        return hf * w_hf, lf * w_lf

    def forward(self, x, band_gate=None):
        f = self.eca(x)
        if self.hf_op == 'plain':
            return self._forward_plain(x, f, band_gate)
        if self.full_res:
            # lapf：全分辨率拉普拉斯幅值直接进 1×1 → 3×3 → BN → CA，尺寸不变，无上采样
            hf = laplacian_full_channels(f)
            hf = self.hf_ca(self.hf_bn(self.hf_conv(self.hf_in(hf))))
            ll = None
        else:
            ll, lh, hl, hh = dwt_haar(f)
        if self.full_res:
            pass
        elif self.hf_op == 'none':
            # 控制臂：整条 HF 支置零（参数保留，参数量与 Haar 版逐位一致）
            hf = torch.zeros_like(f)
        else:
            # HF：细节子带上采样回原分辨率
            hf = torch.cat([lh, hl, hh], dim=1)
            hf = self.hf_up(self.hf_bn(self.hf_conv(self.hf_in(hf))))
            hf = self.hf_ca(hf)
        # LF：近似子带双线性上采样（nolf 时整条不跑，LL 也不参与融合）
        lf = None
        if not self.nolf:
            lf = self.lf_bn(self.lf_in(ll))
            lf = F.interpolate(lf, scale_factor=2, mode="bilinear", align_corners=False)
            lf = self.lf_ca(lf)
        # 跨位置耦合（可选）：编码器同级 FGR 的谱门调制 HF/LF 两支（零参数；nolf 时只用 HF 那一半）
        if band_gate is not None:
            w_hf, w_lf = band_gate.chunk(2, dim=1)
            hf = hf * w_hf
            if lf is not None:
                lf = lf * w_lf
        # CTX：大核上下文 + 自门控
        ctx = self.ctx_bn(self.ctx_conv(f))
        ctx = ctx * torch.sigmoid(self.ctx_gate(ctx))
        # 融合：初始 fuse=0 → 输出 = x（恒等起步）；nolf 时只剩 HF / CTX 两支
        parts = [hf, ctx] if lf is None else [hf, lf, ctx]
        return x + self.cbam(self.fuse(torch.cat(parts, dim=1)))

    def _forward_plain(self, x, f, band_gate=None):
        """ddbectl 对照臂（2026-11-09 规划）：三支全部吃同一普通特征，不做任何频域分解。

        分解本身无参数，各支卷积原样保留 → 参数量与 haar/lap 版逐位一致；
        HF 支输入 [f,f,f]（对位 haar 的 [lh,hl,hh] concat），LF 支直接吃 f（对位 LL）；
        输入已是全分辨率，跳过转置卷积 / 双线性上采样（模块保留但闲置，不影响参数量）。
        fuse 仍是唯一零初始化点 → 恒等起步，同 seed 与不挂 DDBE 的基线逐位等价。
        归因问题：若本臂仍 ≈ +0.5，则 DDBE 的信号来自「拼接改写」而非频率内容
        （results.md §7(3) 的机制问题）。
        """
        hf = self.hf_ca(self.hf_bn(self.hf_conv(self.hf_in(torch.cat([f, f, f], dim=1)))))
        lf = None
        if not self.nolf:
            lf = self.lf_ca(self.lf_bn(self.lf_in(f)))
        if band_gate is not None:
            w_hf, w_lf = band_gate.chunk(2, dim=1)
            hf = hf * w_hf
            if lf is not None:
                lf = lf * w_lf
        ctx = self.ctx_bn(self.ctx_conv(f))
        ctx = ctx * torch.sigmoid(self.ctx_gate(ctx))
        parts = [hf, ctx] if lf is None else [hf, lf, ctx]
        return x + self.cbam(self.fuse(torch.cat(parts, dim=1)))


class CBAMResidual(nn.Module):
    """DDBE 末尾两步的对照臂：1×1（零初始化）+ CBAM，残差加回。

    用途：回答「DDBE 的增益是否只来自融合后的 CBAM」。与 DDBE 同挂载点、同残差
    形式，但不建 HF/LF/CTX 频带支。proj 零初始化保证起点与基线逐位等价；proj 的
    梯度非零，CBAM 会在 proj 打开后被训练（不是死模块）。
    """

    def __init__(self, channels, reduction=8, kernel=7):
        super().__init__()
        self.proj = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.cbam = CBAM(channels, reduction=reduction, kernel=kernel)

    def forward(self, x):
        return x + self.cbam(self.proj(x))


# ACAM 已于 2026-11-20 按用户要求整体移除（不参与任何实验臂）；
# 历史带 ACAM 的快照（_ddbe4_acam / _bdfr2 / _bdfr2_nod）不再被当前代码重建。
