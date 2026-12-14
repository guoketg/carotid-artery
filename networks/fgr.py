"""FGR：Frequency-Gated Rewriter（2026-11-09 自研规划，与 ddbectl/plain 对照互补）。

动机（results.md §7(3)）：DDBE 的增益可能来自「拼接改写」而非频率内容——
ddbectl/plain 把三支改成普通特征，检验「没有频率内容还剩多少增益」；
FGR 反向检验「只有频带内容 + 轻门控」：门不看频带本身，只看各通道的
DCT 谱描述子，改写只作用于两条频带支。若 FGR ≈ DDBE 且 plain ≈ 0，
则增益确实来自频率信息的利用方式而非拼接结构。

结构（恒等起步，「一条链上只能有一个零」）：
    x ────────────────────────────────┐（残差主干）
    ├─ lapf → hf = |Laplacian(x)|（全分辨率，逐样本 z-score，不拆子带、不留低频）
    ├─ DCT 谱描述子：z_c = <cat[x,hf]_c, base_c>，固定多谱基（借用公开算子：
    │   FcaNet, ICCV 2021 的多谱通道注意力思想，此处按论文口径固定 4×4 频率网格）
    ├─ 门 w = σ(Linear(z))，零权重 + bias 2.0 → 初始 w ≈ σ(2.0) ≈ 0.88（接近全开）
    └─ y = x + fuse(w ⊙ hf)，fuse 1×1 零初始化（唯一零点）

门只作用于频带支（C）而不作用于 x 主干：fuse 零初始化下输出逐位 = x，
第 0 步梯度就流向 fuse（直连）与 gate（经 fuse 移动后）——与 DDBE 同型，
不属于「双重零冻死」。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lap import laplacian_full_channels, laplacian_mag
from .wavelet import haar_dwt_channels, laplacian_split_channels


def _dct_bases(channels, height, width, n_freq=16):
    """FcaNet 式固定 DCT 基：(channels, height, width)，每通道一个频率分量。

    频率索引循环取自 4×4 网格：(i, j) = (idx // 4, idx % 4)；
    ω(0,0) = sqrt(1/HW)，其余 sqrt(2/HW)；
    base_c = ω · cos(π(2h+1)i/2H) ⊗ cos(π(2w+1)j/2W)。
    """
    hw = height * width
    bases = torch.zeros(channels, height, width)
    cos_h = [torch.cos(math.pi * (2 * torch.arange(height) + 1) * (idx // 4) / (2 * height))
             for idx in range(n_freq)]
    cos_w = [torch.cos(math.pi * (2 * torch.arange(width) + 1) * (idx % 4) / (2 * width))
             for idx in range(n_freq)]
    for c in range(channels):
        idx = c % n_freq
        omega = (1.0 / hw) ** 0.5 if idx == 0 else (2.0 / hw) ** 0.5
        bases[c] = omega * torch.outer(cos_h[idx], cos_w[idx])
    return bases


class EFF(nn.Module):
    """EFF：Encoder Frequency Fusion（编码器跨尺度频率融合，2026-11-13 设计）。

    动机：FGR 目前只挂在解码器输出；编码器侧此前只有注入式（MFDF/FEM 在 R50 上判负）
    与同尺度改写两条路，缺一个「把深层低频上下文与浅层高频细节真正合起来」的编码器
    级融合。EFF 把 FGR 的通道轴频率门控搬到编码器，并让频带支来自两个尺度：

        y = x + Fuse1x1( w ⊙ [hf(x), lf(ctx)] )
        ctx = Up(Conv1x1(deep))          # deep = 更深一级编码特征（级联）
        w   = σ(Linear(DCT描述子([x, ctx])))

    与 FGR 的差异只有频带内容来源：hf 仍来自本级 x（局部细节），lf 改为深层上下文
    ctx 的低频 LL（语义上下文）。门只看 [x, ctx] 的谱描述子，仍是通道轴逐位置改写。

    级联顺序（FPN 式自顶向下）：y4 = EFF4(x4, x5) → y3 = EFF3(x3, y4) → y2 → y1；
    y1..y4 作为解码器 skip。恒等起步：fuse 零初始化 → 初始 y_i ≡ x_i 逐位相等，
    整条阶梯不改变网络；gate bias 2.0（同 FGR，唯一零点仍是 fuse）。
    参数量：proj C·C_deep + gate 4C²+2C + fuse 2C²+C = 8C²+3C（编码通道逐级翻倍时
    与解码器 FGR 的增量逐位相同，UNet 四级 +2,788,160）。

    EFF-v2（2026-11-13 首跑 87.48 / +0.94 之后的两条改动，各自可单独开）：
      mode='band'：改写核拆成两枚 C→C 零核并联（hf / lf 各走各核），修掉首版
        2C→C 单核把两带内容搅进同一投影的问题——与 FGR whole→FBGR 的同型诊断
        （§5(17) 互覆）同源。参数 +C bias/级（UNet 四级 +960）。
      lf_diff=True：lf 由 LL(ctx) 改为 LL(ctx) − LL(x)，剔掉与 x 自身低频共线的
        部分，门看到的只剩「深层独有的低频增量」。无新增参数。
    两项都关时与首版 EFF 逐位一致（默认），改动不影响历史快照。
    """

    def __init__(self, channels, height, width, deep_channels, n_freq=16,
                 mode="whole", lf_diff=False):
        super().__init__()
        C = channels
        self.mode = mode
        self.lf_diff = lf_diff
        self.proj = nn.Conv2d(deep_channels, C, 1, bias=False)
        self.gate = nn.Linear(2 * C, 2 * C)
        if mode == "band":
            self.fuse_hf = nn.Conv2d(C, C, 1)
            self.fuse_lf = nn.Conv2d(C, C, 1)
        else:
            self.fuse = nn.Conv2d(2 * C, C, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, 2.0)
        for m in ([self.fuse_hf, self.fuse_lf] if mode == "band" else [self.fuse]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.register_buffer(
            'dct_base', _dct_bases(2 * C, height, width, n_freq), persistent=False)

    def forward(self, x, deep):
        ctx = F.interpolate(self.proj(deep), size=x.shape[-2:],
                            mode="bilinear", align_corners=False)
        hf = laplacian_mag(x)                       # 高频：全分辨率纯 Laplacian
        lf = F.interpolate(haar_dwt_channels(ctx)[0], size=x.shape[-2:],
                           mode="bilinear", align_corners=False)   # 低频：显式 Haar LL
        if self.lf_diff:
            ll_x = haar_dwt_channels(x)[0]
            lf = lf - F.interpolate(ll_x, size=x.shape[-2:],
                                    mode="bilinear", align_corners=False)
        gate_in = torch.cat([x, ctx], dim=1)
        z = (gate_in * self.dct_base.unsqueeze(0)).sum(dim=(2, 3))     # (B,2C) DCT 谱描述子
        w = torch.sigmoid(self.gate(z)).unsqueeze(-1).unsqueeze(-1)    # (B,2C,1,1)
        if self.mode == "band":
            w_hf, w_lf = w.chunk(2, dim=1)   # gate 前 C 列管 hf、后 C 列管 lf，不新增门
            return x + self.fuse_hf(w_hf * hf) + self.fuse_lf(w_lf * lf)
        return x + self.fuse(w * torch.cat([hf, lf], dim=1))


class FGRCross(nn.Module):
    """FGR-Cross：把「skip 的高频细节」与「解码器（上采样）的语义低频」分工后回注。

    动机（2026-11-28 用户指派）：FGR 现在两条频带支都取自解码器**自身**的 x，
    等于只用一份特征自娱自乐；而这一步真正缺的是跨路互补——skip 分辨率高、
    纹理/边缘好但语义弱，上采样支语义粗但定位稳（原始尺度 14²/28²）。

    与 ABF（results.md §5(10)，u_L−s_L / s_H−u_H 的纯残差搬运，+0.037 判噪）
    和 EFF（编码器侧跨尺度，lf 取更深一级）的区别有三点：
      ① 保留 FGR 的 DCT 谱门，门看得见 [x, hf, lf] 三份内容，不是固定 α；
      ② 改写落在主链（解码器输出），不在 skip 副本上（FGRSkip 87.76 的教训）；
      ③ 不直接拼两路，而是可选去掉两路的公共成分（diff=True）：
         hf = ReLU(hf_skip − hf_x)、lf = lf_up − lf_skip，
         只搬运「skip 独有的细节 / 上采样独有的低频」，避开共线带来的重复计权。

    y = x + fuse(w ⊙ [hf, lf])，fuse 零初始化 → 初始 y ≡ x 逐位相等（同一套恒等起步）。
    参数：gate 3C→2C、fuse 2C→C（band 档两枚 C→C），与 FGR 同量。
    """

    def __init__(self, channels, height, width, n_freq=16, mode="whole",
                 skip_channels=None, require_skip=False, band="lapf", diff=False):
        super().__init__()
        if band not in ("lapf", "split"):
            raise ValueError("FGRCross: band=%r 不支持，只保留 'lapf' / 'split'" % (band,))
        C = channels
        self.C = C
        self.mode = mode
        self.band = band
        self.diff = bool(diff)
        # require_skip（2026-11-30）：该级在 n_skip 覆盖范围内，skip 必须到位。
        # 缺 skip 时直接抛错，不再退回取 x —— 旧兜底把接线 bug 变成了「自门控」
        # 的合法读数（R50 四臂作废），静默失败比崩溃代价大得多。
        self.require_skip = bool(require_skip)
        # 2026-11-30：R50 前两级 skip 通道 ≠ x 通道（512 vs 256、256 vs 128），
        # 旧版没有投影，一旦 skip 真的传进来 gate_in 就是 3C 以外的宽度而崩。
        # 与 FGRCrossV3.proj_s 同一套写法：一枚 1×1 把 skip 侧频带投到 C。
        self.sk_c = C if skip_channels is None else skip_channels
        self.proj_s = (nn.Conv2d(self.sk_c, C, 1, bias=False)
                       if self.sk_c != C else nn.Identity())
        if band == "split":
            self.gate = nn.Linear(3 * C, 2 * C)
            self.fuse = nn.Conv2d(2 * C, C, 1)
            dct_ch = 3 * C
        else:
            self.gate = nn.Linear(2 * C, C)
            self.fuse = nn.Conv2d(C, C, 1)
            dct_ch = 2 * C
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, 2.0)
        nn.init.zeros_(self.fuse.weight)
        nn.init.zeros_(self.fuse.bias)
        self.register_buffer(
            'dct_base', _dct_bases(dct_ch, height, width, n_freq), persistent=False)

    @staticmethod
    def _split_bands(x):
        """split 档：hf = |d0|+|d1|+|d2|（同一幅拉普拉斯复制三份），lf = Haar LL。"""
        ll, details = laplacian_split_channels(x)
        hf = details[0].abs() + details[1].abs() + details[2].abs()
        return hf, ll

    def forward(self, x, skip=None, up=None):
        def at(t, ref):
            return (t if t.shape[-2:] == ref.shape[-2:] else
                    F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False))
        if skip is None:
            if self.require_skip:
                raise RuntimeError(
                    'FGRCross: 该级在 n_skip 覆盖内，skip 不应为 None（接线错误）。'
                    '不退回取 x —— 那会把 Cross 静默跑成自门控/恒等。')
            src = x                      # 仅 n_skip 之外的级（如 R50 第 4 级 224²）
        else:
            src = skip
        if self.band == "split":
            # split 档（历史口径）：hf 来自 skip 的池化 Laplacian（3× 平滑副本），
            # lf 来自解码上采样支的 Haar LL；diff 时各减公共部分。
            hf_s, ll_s = self._split_bands(src)
            hf_x, ll_x = self._split_bands(x)
            if self.sk_c != self.C:
                if hf_s.shape[1] != self.sk_c:
                    raise RuntimeError(
                        'FGRCross(split): skip 通道 %d ≠ 声明的 skip_channels %d'
                        % (hf_s.shape[1], self.sk_c))
                hf_s = self.proj_s(hf_s)
                ll_s = self.proj_s(ll_s)
            hf_s, hf_x = at(hf_s, x), at(hf_x, x)
            ll_x, ll_s = at(ll_x, x), at(ll_s, x)
            # 旧 Cross split 的 lf 取解码支自身（x），不是上采样支；
            # 这样 gate 输入恒为 3C，与历史 checkpoint 的 gate 形状一致。
            if self.diff:
                hf = F.relu(hf_s - hf_x)
                lf = ll_x - ll_s
            else:
                hf, lf = hf_s, ll_x
            z = (torch.cat([x, hf, lf], dim=1) * self.dct_base.unsqueeze(0)).sum(dim=(2, 3))
            w = torch.sigmoid(self.gate(z)).unsqueeze(-1).unsqueeze(-1)
            return x + self.fuse(w * torch.cat([hf, lf], dim=1))
        # lapf 档：hf 只过一次全分辨率 Laplacian，不拆子带、不取低频、不做差分。
        hf_s = laplacian_full_channels(src)
        if self.sk_c != self.C:
            if hf_s.shape[1] != self.sk_c:
                raise RuntimeError(
                    'FGRCross(lapf): skip 通道 %d ≠ 声明的 skip_channels %d'
                    % (hf_s.shape[1], self.sk_c))
            hf_s = self.proj_s(hf_s)
        hf_s = at(hf_s, x)
        z = (torch.cat([x, hf_s], dim=1) * self.dct_base.unsqueeze(0)).sum(dim=(2, 3))
        w = torch.sigmoid(self.gate(z)).unsqueeze(-1).unsqueeze(-1)
        return x + self.fuse(w * hf_s)


class FGRCrossV3(nn.Module):
    """FGR-Cross v3（2026-11-30 用户批准试跑）：替代式三源门控融合。

    与 FGRCross（v1）的差别：
      ① 融合策略从「残差改写」升级为「三源动态加权 + concat + 1×1 静态混合」：
         y = Fuse1x1([w_x⊙x, w_h⊙m⊙hf_s, w_l⊙lf])，x 本身作为材料参与（全带信息不丢）；
      ② 空间门 m 是「对齐后的相似度」：W_s/W_x 两枚 1×1 把两路 lap 幅值投到公共
         空间，再逐位置通道点积 / sqrt(C) → σ。修掉 v1 diff/相似度门跨空间裸比的
         缺陷（通道无对应、编码器散斑与解码器语义边界错位），对齐由损失训出来；
      ③ lf 取自 ctx（编码器更深层语义）：single = 只用更深一级；agg = 自顶向下
         级联聚合全部更深层。各级 ctx 通道不同，跨级相加需一枚 C_prev→C 横向 1×1
         （agg 比 single 每级多 C_prev·C 参数，C_prev 取上一级解码通道，
          DecoderCup 下例如 64←16；最浅一级无上一级、该核闲置）；
      ④ 默认直接替代（fuse 正常初始化、链上无零核；解码器本就从零训练，无预训练
         统计可保护）；residual=1 回退旧纪律版 y = x + 零核(w⊙[m⊙hf_s, lf])，
         作为「替代 vs 残差」单变量对照。

    初始化：gate 零权重 + bias 2.0（w≈0.88 接近全开，非零不冻梯度）；replace 档
    fuse 默认初始化；residual 档 fuse 零初始化是唯一零点。
    参数（replace 档）：proj C·D + gate 9C²+3C + W_s/W_x 2C² + fuse 3C²+C
    = 14C²+4C+C·D；residual 档 13C²+4C+C·D；gate_m=0 再减 2C²；
    agg 档每级再加 C_prev·C（横向投影，无上一级的那一级闲置）。
    """

    def __init__(self, channels, deep_channels, height, width, n_freq=16,
                 gate_m=True, ctx_mode="single", residual=False, skip_channels=None,
                 prev_channels=None):
        super().__init__()
        C = channels
        self.size = (height, width)
        # R50 第 2 级 skip 通道(64)≠x 通道(128)：把 hf_s 投到 C，统一三源通道
        sk_c = C if skip_channels is None else skip_channels
        self.proj_s = (nn.Conv2d(sk_c, C, 1, bias=False)
                       if sk_c != C else nn.Identity())
        self.gate_m = bool(gate_m)
        self.ctx_mode = ctx_mode
        self.residual = bool(residual)
        self.proj = nn.Conv2d(deep_channels, C, 1, bias=False)
        if self.ctx_mode == "agg" and prev_channels is not None:
            # 横向投影的入口通道 = 上一级 ctx 的通道数，不是 C/2：DecoderCup 的
            # decoder_channels 是 (256,128,64,16)，C=64 那一级的上一级只有 16 通道，
            # 按 C//2 建的核会直接抛 shape 错误（2026-11-30 SPARC-v3-agg 首跑即挂）。
            # 无上一级的那一级不建核，避免留一枚永远不用的参数。
            self.proj_prev = nn.Conv2d(prev_channels, C, 1, bias=False)
        self.gate = nn.Linear(3 * C, 3 * C)
        if self.gate_m:
            self.ws = nn.Conv2d(C, C, 1, bias=False)
            self.wx = nn.Conv2d(C, C, 1, bias=False)
        self.fuse = nn.Conv2d((2 if self.residual else 3) * C, C, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, 2.0)
        if self.residual:
            nn.init.zeros_(self.fuse.weight)
            nn.init.zeros_(self.fuse.bias)
        self.register_buffer(
            'dct_base', _dct_bases(3 * C, height, width, n_freq), persistent=False)

    def make_ctx(self, deep, ctx_prev=None):
        """ctx = Up(1×1(deep))；agg 档再加 Up(1×1(ctx_prev))（级联聚合）。"""
        ctx = F.interpolate(self.proj(deep), size=self.size,
                            mode="bilinear", align_corners=False)
        if self.ctx_mode == "agg" and ctx_prev is not None:
            proj_prev = getattr(self, "proj_prev", None)
            if proj_prev is None:
                raise RuntimeError(
                    "FGRCrossV3(ctx_mode=agg) 收到 ctx_prev 但没有 proj_prev："
                    "构造时未给 prev_channels（该级本应无上一级）")
            ctx = ctx + F.interpolate(proj_prev(ctx_prev), size=self.size,
                                      mode="bilinear", align_corners=False)
        return ctx

    def forward(self, x, skip, ctx):
        hf_s, _ = FGRCross._hf(skip)
        hf_s = self.proj_s(hf_s)
        if hf_s.shape[-2:] != x.shape[-2:]:
            if hf_s.shape[-1] > x.shape[-1]:
                hf_s = F.avg_pool2d(hf_s, 2)
            else:
                hf_s = F.interpolate(hf_s, size=x.shape[-2:], mode="bilinear",
                                     align_corners=False)
        hf_x, _ = FGRCross._hf(x)
        _, lf = FGRCross._hf(ctx)
        gate_in = torch.cat([x, hf_s, lf], dim=1)
        z = (gate_in * self.dct_base.unsqueeze(0)).sum(dim=(2, 3))     # (B,3C)
        w = torch.sigmoid(self.gate(z)).unsqueeze(-1).unsqueeze(-1)    # (B,3C,1,1)
        w_x, w_h, w_l = w.chunk(3, dim=1)
        if self.gate_m:
            C = x.shape[1]
            m = torch.sigmoid((self.ws(hf_s) * self.wx(hf_x)).sum(dim=1, keepdim=True)
                              / math.sqrt(C))                          # (B,1,H,W)
        else:
            m = 1.0
        if self.residual:
            return x + self.fuse(torch.cat([w_h * m * hf_s, w_l * lf], dim=1))
        return self.fuse(torch.cat([w_x * x, w_h * m * hf_s, w_l * lf], dim=1))


class FGR(nn.Module):
    """输入输出同形 (B,C,H,W)。

    return_gate=True 时额外返回逐通道谱门 w (B,C,1,1)，供跨位置耦合使用
    （编码器 FGR → 解码器 DDBE 的频带支，见 DDBE.forward 的 band_gate 与 UNet 的
    couple 开关）。门本身是模块的中间量，导出不改变任何数值与参数量。
    """

    def __init__(self, channels, height, width, n_freq=16, mode="whole", band="lapf"):
        super().__init__()
        if band not in ("lapf", "split"):
            raise ValueError("FGR: band=%r 不支持，只保留 'lapf' / 'split'" % (band,))
        C = channels
        self.mode = mode
        self.band = band
        # band='lapf'（2026-12-01 用户口径）：频带支只过一个全分辨率 Laplacian 算子，
        # 不拆分、不池化回填、不留低频——去掉「为对齐小波变换」做的那套分解重建。
        # 门输入 2C（x、hf），输出 C 个逐通道门，改写核 C→C。
        if band == "split":
            self.gate = nn.Linear(3 * C, 2 * C)
            self.fuse = nn.Conv2d(2 * C, C, 1)
            dct_ch = 3 * C
        else:
            self.gate = nn.Linear(2 * C, C)
            self.fuse = nn.Conv2d(C, C, 1)
            dct_ch = 2 * C
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, 2.0)
        nn.init.zeros_(self.fuse.weight)
        nn.init.zeros_(self.fuse.bias)
        self.register_buffer(
            'dct_base', _dct_bases(dct_ch, height, width, n_freq), persistent=False)
        # 2026-11-25：门控加权边界损失（--loss rhd --rhd_gate 1）需要一张空间图。
        # 门 w 是逐通道标量、没有空间分辨率；这里导出「门控后的高频响应」：
        #   gated_hf = mean_c(w_hf) ⊙ mean_c(hf)，形状 (B,1,H,W)
        # 语义 = 该位置的高频证据 × 门对其的信任度。detach 后仅作损失掩码，
        # 不参与反传（避免与主损失共享二阶图）。export_hf=False 时行为与历史逐位一致。
        self.export_hf = False
        self.last_gated_hf = None

    def forward(self, x, return_gate=False):
        if self.band == "split":
            ll, details = laplacian_split_channels(x)
            hf = F.interpolate(details[0].abs() + details[1].abs() + details[2].abs(),
                               size=x.shape[-2:], mode="bilinear", align_corners=False)
            lf = F.interpolate(ll, size=x.shape[-2:], mode="bilinear", align_corners=False)
            z = (torch.cat([x, hf, lf], dim=1) * self.dct_base.unsqueeze(0)).sum(dim=(2, 3))
            w = torch.sigmoid(self.gate(z)).unsqueeze(-1).unsqueeze(-1)
            if self.export_hf:
                w_hf = w.chunk(2, dim=1)[0]
                self.last_gated_hf = (w_hf.mean(dim=1, keepdim=True)
                                      * hf.mean(dim=1, keepdim=True)).detach()
            y = x + self.fuse(w * torch.cat([hf, lf], dim=1))
            return (y, w) if return_gate else y
        hf = laplacian_full_channels(x)
        z = (torch.cat([x, hf], dim=1) * self.dct_base.unsqueeze(0)).sum(dim=(2, 3))
        w = torch.sigmoid(self.gate(z)).unsqueeze(-1).unsqueeze(-1)
        if self.export_hf:
            self.last_gated_hf = (w.mean(dim=1, keepdim=True)
                                  * hf.mean(dim=1, keepdim=True)).detach()
        y = x + self.fuse(w * hf)
        return (y, w) if return_gate else y
