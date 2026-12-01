# coding=utf-8
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import copy
import logging
import math

def pjoin(*args):
    """拼接 npz 权重键名，固定用正斜杠（Windows 下 os.path.join 会生成反斜杠，导致 KeyError）"""
    return "/".join(args)

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from torch.nn import CrossEntropyLoss, Dropout, Softmax, Linear, Conv2d, LayerNorm
from torch.nn.modules.utils import _pair
from scipy import ndimage
from . import vit_seg_configs as configs
from .vit_seg_modeling_resnet_skip import ResNetV2
from .wavelet import build_hf_image, build_edge_map
from .ddbe import DDBE
from .bdfr_v2 import DDBEv2
from .hf_branch import HFBranch, FAM, HF_DET_CHANNELS
from .sdf import SDFHead


logger = logging.getLogger(__name__)


ATTENTION_Q = "MultiHeadDotProductAttention_1/query"
ATTENTION_K = "MultiHeadDotProductAttention_1/key"
ATTENTION_V = "MultiHeadDotProductAttention_1/value"
ATTENTION_OUT = "MultiHeadDotProductAttention_1/out"
FC_0 = "MlpBlock_3/Dense_0"
FC_1 = "MlpBlock_3/Dense_1"
ATTENTION_NORM = "LayerNorm_0"
MLP_NORM = "LayerNorm_2"


def np2th(weights, conv=False):
    """Possibly convert HWIO to OIHW."""
    if conv:
        weights = weights.transpose([3, 2, 0, 1])
    return torch.from_numpy(weights)


def swish(x):
    return x * torch.sigmoid(x)


ACT2FN = {"gelu": torch.nn.functional.gelu, "relu": torch.nn.functional.relu, "swish": swish}


class Attention(nn.Module):
    def __init__(self, config, vis):
        super(Attention, self).__init__()
        self.vis = vis
        self.num_attention_heads = config.transformer["num_heads"]
        self.attention_head_size = int(config.hidden_size / self.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = Linear(config.hidden_size, self.all_head_size)
        self.key = Linear(config.hidden_size, self.all_head_size)
        self.value = Linear(config.hidden_size, self.all_head_size)

        self.out = Linear(config.hidden_size, config.hidden_size)
        self.attn_dropout = Dropout(config.transformer["attention_dropout_rate"])
        self.proj_dropout = Dropout(config.transformer["attention_dropout_rate"])

        self.softmax = Softmax(dim=-1)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states):
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_probs = self.softmax(attention_scores)
        weights = attention_probs if self.vis else None
        attention_probs = self.attn_dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        attention_output = self.out(context_layer)
        attention_output = self.proj_dropout(attention_output)
        return attention_output, weights


class Mlp(nn.Module):
    def __init__(self, config):
        super(Mlp, self).__init__()
        self.fc1 = Linear(config.hidden_size, config.transformer["mlp_dim"])
        self.fc2 = Linear(config.transformer["mlp_dim"], config.hidden_size)
        self.act_fn = ACT2FN["gelu"]
        self.dropout = Dropout(config.transformer["dropout_rate"])

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.normal_(self.fc1.bias, std=1e-6)
        nn.init.normal_(self.fc2.bias, std=1e-6)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act_fn(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class Embeddings(nn.Module):
    """Construct the embeddings from patch, position embeddings.
    """
    def __init__(self, config, img_size, in_channels=3):
        super(Embeddings, self).__init__()
        self.hybrid = None
        self.config = config
        img_size = _pair(img_size)

        if config.patches.get("grid") is not None:   # ResNet
            grid_size = config.patches["grid"]
            patch_size = (img_size[0] // 16 // grid_size[0], img_size[1] // 16 // grid_size[1])
            patch_size_real = (patch_size[0] * 16, patch_size[1] * 16)
            n_patches = (img_size[0] // patch_size_real[0]) * (img_size[1] // patch_size_real[1])
            self.hybrid = True
        else:
            patch_size = _pair(config.patches["size"])
            n_patches = (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1])
            self.hybrid = False

        if self.hybrid:
            self.hybrid_model = ResNetV2(block_units=config.resnet.num_layers,
                                         width_factor=config.resnet.width_factor,
                                         in_channels=in_channels)
            in_channels = self.hybrid_model.width * 16
        self.patch_embeddings = Conv2d(in_channels=in_channels,
                                       out_channels=config.hidden_size,
                                       kernel_size=patch_size,
                                       stride=patch_size)
        self.position_embeddings = nn.Parameter(torch.zeros(1, n_patches, config.hidden_size))

        self.dropout = Dropout(config.transformer["dropout_rate"])


    def forward(self, x):
        if self.hybrid:
            x, features = self.hybrid_model(x)
        else:
            features = None
        x = self.patch_embeddings(x)  # (B, hidden. n_patches^(1/2), n_patches^(1/2))
        x = x.flatten(2)
        x = x.transpose(-1, -2)  # (B, n_patches, hidden)

        embeddings = x + self.position_embeddings
        embeddings = self.dropout(embeddings)
        return embeddings, features


class Block(nn.Module):
    def __init__(self, config, vis):
        super(Block, self).__init__()
        self.hidden_size = config.hidden_size
        self.attention_norm = LayerNorm(config.hidden_size, eps=1e-6)
        self.ffn_norm = LayerNorm(config.hidden_size, eps=1e-6)
        self.ffn = Mlp(config)
        self.attn = Attention(config, vis)

    def forward(self, x):
        h = x
        x = self.attention_norm(x)
        x, weights = self.attn(x)
        x = x + h

        h = x
        x = self.ffn_norm(x)
        x = self.ffn(x)
        x = x + h
        return x, weights

    def load_from(self, weights, n_block):
        ROOT = f"Transformer/encoderblock_{n_block}"
        with torch.no_grad():
            query_weight = np2th(weights[pjoin(ROOT, ATTENTION_Q, "kernel")]).view(self.hidden_size, self.hidden_size).t()
            key_weight = np2th(weights[pjoin(ROOT, ATTENTION_K, "kernel")]).view(self.hidden_size, self.hidden_size).t()
            value_weight = np2th(weights[pjoin(ROOT, ATTENTION_V, "kernel")]).view(self.hidden_size, self.hidden_size).t()
            out_weight = np2th(weights[pjoin(ROOT, ATTENTION_OUT, "kernel")]).view(self.hidden_size, self.hidden_size).t()

            query_bias = np2th(weights[pjoin(ROOT, ATTENTION_Q, "bias")]).view(-1)
            key_bias = np2th(weights[pjoin(ROOT, ATTENTION_K, "bias")]).view(-1)
            value_bias = np2th(weights[pjoin(ROOT, ATTENTION_V, "bias")]).view(-1)
            out_bias = np2th(weights[pjoin(ROOT, ATTENTION_OUT, "bias")]).view(-1)

            self.attn.query.weight.copy_(query_weight)
            self.attn.key.weight.copy_(key_weight)
            self.attn.value.weight.copy_(value_weight)
            self.attn.out.weight.copy_(out_weight)
            self.attn.query.bias.copy_(query_bias)
            self.attn.key.bias.copy_(key_bias)
            self.attn.value.bias.copy_(value_bias)
            self.attn.out.bias.copy_(out_bias)

            mlp_weight_0 = np2th(weights[pjoin(ROOT, FC_0, "kernel")]).t()
            mlp_weight_1 = np2th(weights[pjoin(ROOT, FC_1, "kernel")]).t()
            mlp_bias_0 = np2th(weights[pjoin(ROOT, FC_0, "bias")]).t()
            mlp_bias_1 = np2th(weights[pjoin(ROOT, FC_1, "bias")]).t()

            self.ffn.fc1.weight.copy_(mlp_weight_0)
            self.ffn.fc2.weight.copy_(mlp_weight_1)
            self.ffn.fc1.bias.copy_(mlp_bias_0)
            self.ffn.fc2.bias.copy_(mlp_bias_1)

            self.attention_norm.weight.copy_(np2th(weights[pjoin(ROOT, ATTENTION_NORM, "scale")]))
            self.attention_norm.bias.copy_(np2th(weights[pjoin(ROOT, ATTENTION_NORM, "bias")]))
            self.ffn_norm.weight.copy_(np2th(weights[pjoin(ROOT, MLP_NORM, "scale")]))
            self.ffn_norm.bias.copy_(np2th(weights[pjoin(ROOT, MLP_NORM, "bias")]))


class Encoder(nn.Module):
    def __init__(self, config, vis):
        super(Encoder, self).__init__()
        self.vis = vis
        self.layer = nn.ModuleList()
        self.encoder_norm = LayerNorm(config.hidden_size, eps=1e-6)
        for _ in range(config.transformer["num_layers"]):
            layer = Block(config, vis)
            self.layer.append(copy.deepcopy(layer))

    def forward(self, hidden_states):
        attn_weights = []
        for layer_block in self.layer:
            hidden_states, weights = layer_block(hidden_states)
            if self.vis:
                attn_weights.append(weights)
        encoded = self.encoder_norm(hidden_states)
        return encoded, attn_weights


class Transformer(nn.Module):
    def __init__(self, config, img_size, vis, in_channels=3):
        super(Transformer, self).__init__()
        self.embeddings = Embeddings(config, img_size=img_size, in_channels=in_channels)
        self.encoder = Encoder(config, vis)

    def forward(self, input_ids):
        embedding_output, features = self.embeddings(input_ids)
        encoded, attn_weights = self.encoder(embedding_output)  # (B, n_patch, hidden)
        return encoded, attn_weights, features


class Conv2dReLU(nn.Sequential):
    def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size,
            padding=0,
            stride=1,
            use_batchnorm=True,
    ):
        conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=not (use_batchnorm),
        )
        relu = nn.ReLU(inplace=True)

        bn = nn.BatchNorm2d(out_channels)

        super(Conv2dReLU, self).__init__(conv, bn, relu)


class DecoderBlock(nn.Module):
    def __init__(
            self,
            in_channels,
            out_channels,
            skip_channels=0,
            use_batchnorm=True,
    ):
        super().__init__()
        self.conv1 = Conv2dReLU(
            in_channels + skip_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=use_batchnorm,
        )
        self.conv2 = Conv2dReLU(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=use_batchnorm,
        )
        self.up = nn.UpsamplingBilinear2d(scale_factor=2)

    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class SegmentationHead(nn.Sequential):

    def __init__(self, in_channels, out_channels, kernel_size=3, upsampling=1):
        conv2d = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2)
        upsampling = nn.UpsamplingBilinear2d(scale_factor=upsampling) if upsampling > 1 else nn.Identity()
        super().__init__(conv2d, upsampling)


class FullResEvidenceHead(nn.Module):
    """224² 全分辨率证据支路：把原图的多尺度局部统计量接到解码器最细一级。

    解码器末级（224²/16ch）既无 skip、也不接触原图，最细图像证据只到 112²。
    本模块在该级补 4 个原图派生通道（I / 5×5 均值 / 21×21 均值 / 9×9 局部标准差），
    输出 logits 残差；末层零初始化 → 起点与基线逐位等价。
    """

    def __init__(self, dec_ch, num_classes=2, mid_ch=16):
        super().__init__()
        self.conv1 = nn.Conv2d(dec_ch + 4, mid_ch, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(mid_ch)
        self.conv2 = nn.Conv2d(mid_ch, mid_ch, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(mid_ch)
        self.conv3 = nn.Conv2d(mid_ch, num_classes, 1)
        nn.init.zeros_(self.conv3.weight)
        nn.init.zeros_(self.conv3.bias)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x, img):
        m5 = F.avg_pool2d(img, 5, 1, 2)
        m21 = F.avg_pool2d(img, 21, 1, 10)
        avg9 = F.avg_pool2d(img, 9, 1, 4)
        var9 = F.avg_pool2d(img * img, 9, 1, 4) - avg9 * avg9
        s9 = torch.sqrt(var9.clamp_min(1e-6))
        h = self.act(self.norm1(self.conv1(torch.cat([x, img, m5, m21, s9], dim=1))))
        h = self.act(self.norm2(self.conv2(h)))
        return self.conv3(h)


class DecoderCup(nn.Module):
    def __init__(self, config, ffusion=False, edge_fusion=False, edge_gate="spatial"):
        super().__init__()
        self.config = config
        head_channels = 512
        self.conv_more = Conv2dReLU(
            config.hidden_size,
            head_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=True,
        )
        decoder_channels = config.decoder_channels
        in_channels = [head_channels] + list(decoder_channels[:-1])
        out_channels = decoder_channels

        if self.config.n_skip != 0:
            skip_channels = self.config.skip_channels
            for i in range(4-self.config.n_skip):  # re-select the skip channels according to n_skip
                skip_channels[3-i]=0

        else:
            skip_channels=[0,0,0,0]

        blocks = [
            DecoderBlock(in_ch, out_ch, sk_ch) for in_ch, out_ch, sk_ch in zip(in_channels, out_channels, skip_channels)
        ]
        self.blocks = nn.ModuleList(blocks)
        # FreqFusion（NeurIPS 2024）：替换 up + cat，挂在与 skip 同级的融合点
        if ffusion:
            from .freqfusion import FreqFusion
            self.ffs = nn.ModuleList([
                FreqFusion(c_high=ic, c_low=sk) if sk > 0 else None
                for ic, sk in zip(in_channels, skip_channels)])
        else:
            self.ffs = None
        # R-GEF（可靠性门控边缘融合）：挂在解码器每个有 skip 的融合点，
        # 残差注入 skip' = skip + γ·(r ⊙ E)，γ 零初始化 → 起点与基线完全等价。
        # 由 VisionTransformer 在全部基础权重初始化之后调用 attach_edge_fusion()，
        # 保证同 seed 的基础权重与不挂的版本逐位对齐。
        self.egf = None
        self._in_channels = in_channels
        self._skip_channels = skip_channels
        # DDBE 由 VisionTransformer 在全部基础权重初始化之后挂上（保证同 seed RNG 对齐）
        self.ddbe = None
        self.ddbe_idx = -1
        self.ddbe_all = None
        # ACAM 已于 2026-11-20 移除，skip 融合固定走 concat
        # FDS（Syn-Net Eq.13）：非空时 forward 额外返回三级辅助 logits
        self.fds = None
        # 多尺度深监督（--ds）：56²/112² 两侧解码中间特征挂 1×1 头，
        # 非空时 forward 额外返回这两级辅助 logits（推理不参与评测）
        self.ds_heads = None
        # FEM（--r50_fdf 解码器四级）/ FGR（--fgr）：同样由 VisionTransformer 最后挂载
        self.fem_dec = None
        self.fgr_all = None
        self.fgr_cross = False
        self.fgr_v3 = False
        # FreqDINO 移植（--fd_mfea / --fd_fgbr）：四级全挂（28²/256 → 56²/128 →
        # 112²/64 → 224²/16），每级独立实例；同样最后挂载保证 RNG 对齐
        self.fd_mfea = None
        self.fd_fgbr = None
        # 解码器 WRMM（--dec_wrmm）：由 VisionTransformer 在全部基础权重初始化之后挂
        # （同 fgr_all / fem_dec），保证同 seed 的基础权重与不挂载版本逐位对齐
        self.dec_wrmm_all = None

    def attach_edge_fusion(self, gate_mode="spatial", init_gamma=0.0, kind="rel", depth=1):
        """在全部基础权重初始化之后挂边缘融合模块（保证同 seed 的基础权重逐位对齐）。

        init_gamma：注入强度 γ 的初值。0 时起点与基线逐位等价，但实测 200ep 后
        γ 仍停在 ±0.005（模块等于没打开），因此修正版用 0.1 让模块从头就参与优化。
        kind：rel = R-GEF 单支拉普拉斯；mref = MREF 多支（多尺度拉普拉斯 + Sobel
              + 斑点噪声图 + 双头门控）；fem = FDFUNet 的 FEM（MFDF + ASCA）。
        depth：仅 mref 生效——每个 skip 汇合点上串联的 MREF 块数（4 = 级联 4 块）。
        """
        if kind == "fem":
            from .edge_fusion import FEMFusion as _Mod
            base = int(self.config.patches.grid[0])   # 14（224 输入 / patch 16）
            self.egf = nn.ModuleList([
                _Mod(sk, base * 2 ** (i + 1), base * 2 ** (i + 1), init_gamma=init_gamma)
                if sk > 0 else None
                for i, sk in enumerate(self._skip_channels)])
            return
        if kind in ("abf", "abftied"):
            from .edge_fusion import AsymBandFusion as _Mod
            self.egf = nn.ModuleList([
                _Mod(sk, x_channels=ic, tied=(kind == "abftied"), init_gamma=init_gamma)
                if sk > 0 else None
                for ic, sk in zip(self._in_channels, self._skip_channels)])
            return
        if kind == "mref":
            from .edge_fusion import CascadeEdgeFusion as _Mod
            self.egf = nn.ModuleList([
                _Mod(sk, x_channels=ic, depth=depth, init_gamma=init_gamma) if sk > 0 else None
                for ic, sk in zip(self._in_channels, self._skip_channels)])
            return
        from .edge_fusion import ReliabilityGatedEdgeFusion
        self.egf = nn.ModuleList([
            ReliabilityGatedEdgeFusion(sk, x_channels=ic, gate_mode=gate_mode,
                                       init_gamma=init_gamma) if sk > 0 else None
            for ic, sk in zip(self._in_channels, self._skip_channels)])

    def forward(self, hidden_states, features=None):
        B, n_patch, hidden = hidden_states.size()  # reshape from (B, n_patch, hidden) to (B, h, w, hidden)
        h, w = int(np.sqrt(n_patch)), int(np.sqrt(n_patch))
        x = hidden_states.permute(0, 2, 1)
        x = x.contiguous().view(B, hidden, h, w)
        x = self.conv_more(x)
        bott = x  # 14²/512，v3 的 level0 语义来源
        aux = [] if self.fds is not None else None
        if aux is not None:
            aux.append(x)          # 14² / 512（conv_more 输出）
        ds_aux = [] if self.ds_heads is not None else None
        if getattr(self, 'fgr_v3', False):
            # ctx 自顶向下：level0←瓶颈、level1←feat0、level2←feat1、level3←feat2
            if features is not None and len(features) >= 3:
                deeps = (bott, features[0], features[1], features[2])
            else:
                deeps = (bott, bott, bott, bott)
            ctxs, prev = [None] * 4, None
            for i in (3, 2, 1, 0):
                ctxs[i] = self.fgr_all[i].make_ctx(deeps[i], prev)
                prev = ctxs[i]
            self._v3_ctxs = ctxs
        for i, decoder_block in enumerate(self.blocks):
            if features is not None:
                skip = features[i] if (i < self.config.n_skip) else None
            else:
                skip = None
            if skip is not None and self.egf is not None and self.egf[i] is not None:
                # R-GEF：边缘按逐像素可靠性残差注入 skip
                skip = self.egf[i](skip, x)
            if skip is not None and self.ffs is not None and self.ffs[i] is not None:
                # FreqFusion 自己完成上采样 + 融合，输出通道 = 原 up+cat 的通道
                x = self.ffs[i](x, skip)
                x = decoder_block.conv2(decoder_block.conv1(x))
            else:
                x = decoder_block(x, skip=skip)
            if self.ddbe is not None and i == self.ddbe_idx:
                x = self.ddbe(x)
            if self.ddbe_all is not None:
                x = self.ddbe_all[i](x)
            if self.fem_dec is not None:
                x = self.fem_dec[i](x)
            if self.fgr_all is not None:
                if getattr(self, 'fgr_v3', False):
                    sk = skip if skip is not None else x
                    x = self.fgr_all[i](x, sk, self._v3_ctxs[i])
                elif getattr(self, 'fgr_cross', False):
                    x = self.fgr_all[i](x, skip=skip)
                else:
                    x = self.fgr_all[i](x)
            if self.fd_mfea is not None:
                x = self.fd_mfea[i](x)
            if self.fd_fgbr is not None:
                x = self.fd_fgbr[i](x)
            if self.dec_wrmm_all is not None:
                x = self.dec_wrmm_all[i](x)
            if aux is not None and i in (0, 1):
                aux.append(x)      # 28² / 256（block0 后）、56² / 128（block1 后）
            if ds_aux is not None:
                # 深监督：解码 56² 与 112² 两级各出一个辅助 logits（权重浅层更大）
                if i == 1:
                    ds_aux.append((self.ds_heads['h56'](x), 0.15))
                elif i == 2:
                    ds_aux.append((self.ds_heads['h112'](x), 0.3))
        if aux is not None:
            aux = self.fds(aux)
            return x, (aux + ds_aux if ds_aux else aux)
        if ds_aux is not None:
            return x, ds_aux
        return x


class DecoderCupBDFR(nn.Module):
    """BDFR-Net 忠实版解码器（Eq.1–6）。

    每级：DDBE(解码特征) → 上采样 → concat(编码 skip) → conv 细化。
    ACAM（论文 Eq.7–10）已于 2026-11-20 整体移除，skip 融合固定为 concat。
    TransUNet 的 skip 在 28/56/112（比解码特征 14/28/56 浅一个八度），
    融合只能落在上采样之后，这是骨干决定的相位差。
    """

    def __init__(self, config, use_ddbe=True, wave_op='haar', nolf=False):
        super(DecoderCupBDFR, self).__init__()
        self.config = config
        self.n_skip = config.n_skip
        self.use_ddbe = use_ddbe
        self.wave_op = wave_op
        self.nolf = bool(nolf)
        head_channels = 512
        self.conv_more = Conv2dReLU(config.hidden_size, head_channels, 3, padding=1, use_batchnorm=True)
        decoder_channels = list(config.decoder_channels)
        in_channels = [head_channels] + decoder_channels[:-1]
        skip_channels = list(config.skip_channels)  # 拷贝，避免原地改 config
        for i in range(4 - self.n_skip):
            skip_channels[3 - i] = 0
        self.ups = nn.ModuleList([nn.UpsamplingBilinear2d(scale_factor=2) for _ in in_channels])
        self.conv1 = nn.ModuleList([
            Conv2dReLU(ic + sk, oc, 3, padding=1, use_batchnorm=True)
            for ic, oc, sk in zip(in_channels, decoder_channels, skip_channels)])
        self.conv2 = nn.ModuleList([
            Conv2dReLU(oc, oc, 3, padding=1, use_batchnorm=True) for oc in decoder_channels])
        if use_ddbe:
            self.ddbe = nn.ModuleList(
                [DDBEv2(c, wave_op=wave_op, nolf=nolf) for c in in_channels])
        self.fds = None  # BDFR 版不接 FDS

    def forward(self, hidden_states, features=None):
        b, n_patch, hidden = hidden_states.size()
        h, w = int(np.sqrt(n_patch)), int(np.sqrt(n_patch))
        x = hidden_states.permute(0, 2, 1).contiguous().view(b, hidden, h, w)
        x = self.conv_more(x)
        for i, (up, c1, c2) in enumerate(zip(self.ups, self.conv1, self.conv2)):
            if self.use_ddbe:
                x = self.ddbe[i](x)
            x = up(x)
            skip = features[i] if (features is not None and i < self.n_skip) else None
            if skip is not None:
                x = torch.cat([x, skip], dim=1)
            x = c2(c1(x))
        return x


class FDSHeads(nn.Module):
    """Flux Deep Supervision（Syn-Net Eq.13）的三级辅助头。

    挂在解码器 14²/512、28²/256、56²/128 上，各 1×1 卷积出 logits；
    返回 [(logits, weight), ...]，权重 0.2 / 0.3 / 0.5（论文由深到浅递增）。
    辅助 logits 由 trainer 双线性上采样到 GT 分辨率后算损失。
    """

    def __init__(self, channels=(512, 256, 128), num_classes=2, weights=(0.2, 0.3, 0.5)):
        super(FDSHeads, self).__init__()
        self.heads = nn.ModuleList([nn.Conv2d(c, num_classes, 1) for c in channels])
        self.weights = weights

    def forward(self, feats):
        return [(head(f), w) for head, f, w in zip(self.heads, feats, self.weights)]


class VisionTransformer(nn.Module):
    def __init__(self, config, img_size=224, num_classes=21843, zero_head=False, vis=False,
                 edge_in=False, edge_op="wavelet", ddbe_level=0,
                 ddbe_hf_op="haar", ddbe_nolf=0, hf_branch=False, hf_lambda=0.3,
                 bdfr_v2=False, bdfr_ddbe=True, bdfr_wave_op="haar", bdfr_nolf=0,
                 ffusion=False, edge_fusion=False, edge_gate="spatial", edge_gamma=0.0,
                 edge_kind="rel", edge_depth=1, r50_fdf="none", fgr=False, fgr_mode="whole",
                 fgr_pos="dec", fgr_cross=False, fgr_cross_diff=False, fgr_band="split",
                 fgr_v3=False, fgr_ctx="single", fgr_gate_m=True, fgr_residual=False,
                 brp=False, brp_levels="1,2", brp_gate=False, brp_control=False,
                 fd_mfea=False, fd_fgbr=False, head_hr=False, edge_branch=False,
                 edge_fuse="none", sdf="none", sdf_tau=12.0, ds=False,
                 dec_wrmm=0, dec_wrmm_op="haar", dec_wrmm_mlkm=0, dec_wrmm_nolf=0):
        super(VisionTransformer, self).__init__()
        self.num_classes = num_classes
        self.zero_head = zero_head
        self.classifier = config.classifier
        # edge_in：stem 吃 4 通道（原图 3 + 边缘图 1），边缘特征融合的输入级版本
        # edge_op：边缘图算子，wavelet（默认，λ=0，与旧行为逐位一致）/ sobel / laplacian 等
        self.edge_in = edge_in
        self.edge_op = edge_op
        self.transformer = Transformer(config, img_size, vis,
                                       in_channels=4 if edge_in else 3)
        # bdfr_v2：BDFR-Net 忠实解码器（DDBE×4，skip 融合固定 concat）
        self.bdfr_v2 = bdfr_v2
        if bdfr_v2:
            self.decoder = DecoderCupBDFR(config, use_ddbe=bdfr_ddbe, wave_op=bdfr_wave_op,
                                          nolf=bool(bdfr_nolf))
        else:
            self.decoder = DecoderCup(config, ffusion=ffusion)
        self.segmentation_head = SegmentationHead(
            in_channels=config['decoder_channels'][-1],
            out_channels=config['n_classes'],
            kernel_size=3,
        )
        self.config = config
        # ddbe_level 1~3 = 解码器第 N 级输出（实际 28/56/112/224，level3=112×112/64ch）挂 DDBE；
        # 4 = 四级全挂 DDBE×4（BDFR-Net 完整版，消融「挂几层」）。
        # 必须最后再建：否则随机数消耗顺序改变，同 seed 的基础权重与不挂的版本不再对齐。
        if ddbe_level == 4:
            self.decoder.ddbe_all = nn.ModuleList(
                [DDBE(c, hf_op=ddbe_hf_op, nolf=bool(ddbe_nolf)) for c in config.decoder_channels])
        elif ddbe_level:
            self.decoder.ddbe = DDBE(config.decoder_channels[ddbe_level - 1],
                                     hf_op=ddbe_hf_op, nolf=bool(ddbe_nolf))
            self.decoder.ddbe_idx = ddbe_level - 1
        # hf_branch = GobletNet 式：轻量 HF 特征支 + FAM 与 skip 逐级互标定（批次 2）。
        # 高频图 H = HL+LH+HH+λ·LL 在 forward 内现算（λ 固定超参，不进 state_dict）。
        # 同样必须等全部基础权重建完再创建（RNG 对齐纪律），恒等起步见 hf_branch.py。
        self.hf_lambda = hf_lambda
        if hf_branch:
            sem_ch = list(config.skip_channels[:config.n_skip])  # [512, 256, 64] 深→浅
            det_ch = HF_DET_CHANNELS                              # [32, 64, 128] 浅→深
            self.hf_net = HFBranch()
            self.hf_fams = nn.ModuleList([
                FAM(sem_ch=sem_ch[2], det_ch=det_ch[0]),   # 112²
                FAM(sem_ch=sem_ch[1], det_ch=det_ch[1]),   # 56²
                FAM(sem_ch=sem_ch[0], det_ch=det_ch[2]),   # 28²
            ])
            # 最小移植官方 decoder 的 cat(x2_fa)：1×1 det→sem 零初始化加进 skip
            self.hf_inject = nn.ModuleList([
                nn.Conv2d(det_ch[0], sem_ch[2], 1, bias=False),   # 32→64 @112
                nn.Conv2d(det_ch[1], sem_ch[1], 1, bias=False),   # 64→256 @56
                nn.Conv2d(det_ch[2], sem_ch[0], 1, bias=False),   # 128→512 @28
            ])
            for inj in self.hf_inject:
                nn.init.zeros_(inj.weight)
        else:
            self.hf_net = None
        # --r50_fdf（2026-11-09 规划）：FDFUNet 三模块渐进挂 R50 编码器四级（A1/A2/A3）。
        # 全部「外加不替换」：DRDAC 经残差钩子零初始化恒等起步（TF32 下 pass-through
        # conv 不精确，必须走 x + branch），FEM 保持论文口径 inline 不包 γ。
        # 挂载放在全部基础权重初始化之后（RNG 对齐纪律）。
        if r50_fdf in ("drdac", "drdac_mfdf", "full"):
            from .fdfunet import DRDAC
            hm = self.transformer.embeddings.hybrid_model
            hm.fdf_drdac = nn.ModuleList([DRDAC(c, c) for c in (64, 256, 512, 1024)])
            with torch.no_grad():
                for blk in hm.fdf_drdac:
                    # 恒等起步 = fuse 全零 + ResNetV2.forward 的残差钩子（x + drdac(x)）。
                    # 不能用 eye 让 x 过恒等 conv：TF32 下 cuDNN 会把输入激活舍入到
                    # 10-bit 尾数（1.0×TF32(x) ≠ x），四级复累 → logits 差 O(1)；
                    # 残差 + 零初始化（0×任何值 = 0）与 DDBE 同型，逐位精确等价不挂版本
                    nn.init.zeros_(blk.fuse.weight)
        if r50_fdf in ("drdac_mfdf", "full"):
            from .fdfunet import FEM
            hm = self.transformer.embeddings.hybrid_model
            # 编码器四级：root 112²/64 → block1 55²/256（TransUNet 的 padding hack 发生在
            # 挂载点之后——112² 经 3/2 maxpool 实际是 55²）→ block2 28²/512 → block3 14²/1024；
            # 模块挂 pad 前（refined x 继续进下一级，inline 同 FDFUNet 主链），FEM 按实际分辨率注册
            hm.fdf_fem = nn.ModuleList([
                FEM(c, hh, ww, use_asca=(r50_fdf == "full"))
                for c, hh, ww in ((64, 112, 112), (256, 55, 55), (512, 28, 28), (1024, 14, 14))])
            # 解码器四级：28²/256 → 56²/128 → 112²/64 → 224²/16
            self.decoder.fem_dec = nn.ModuleList([
                FEM(c, s, s, use_asca=(r50_fdf == "full"))
                for c, s in zip(config.decoder_channels, (28, 56, 112, 224))])
        # --fgr（2026-11-09 规划）：FGR 频门改写挂解码器四级输出（拉普拉斯频带 +
        # FcaNet 式 DCT 谱门 + 1×1 改写，fuse 零初始化恒等起步；与 ddbectl/plain 互补）
        # fgr_pos（2026-11-14）：dec = 解码器四级输出（默认）；enc = R50 编码器四级
        # 主链（inline 改写后继续下采样，参数量 8C²+3C/级，四级 +11.05M）。
        if fgr and fgr_pos == 'dec':
            self.fgr_cross = bool(fgr_cross)
            # 2026-11-30 接线修复：上面那行设在 VisionTransformer 上，只供下方 725 行
            # 选模块类用；而前向 DecoderCup.forward:514 读的是 decoder 自己的同名属性
            # （422 行初始化 False 后从未赋值），导致 skip 永远传不进去，Cross 退化成
            # 自门控（raw）/ 恒等+偏置（diff）。这里补设 decoder 侧，与 fgr_v3 一致。
            self.decoder.fgr_cross = bool(fgr_cross)
            self.decoder.fgr_v3 = bool(fgr_v3)
            if self.decoder.fgr_v3:
                # v3：替代式三源门控融合；ctx 取编码器更深层（瓶颈/feat0/feat1/feat2）
                from .fgr import FGRCrossV3
                deep_chs = (512, config.skip_channels[0], config.skip_channels[1],
                            config.skip_channels[2])
                sk_chs = (config.skip_channels[0], config.skip_channels[1],
                          config.skip_channels[2], config.decoder_channels[3])
                self.decoder.fgr_all = nn.ModuleList([
                    FGRCrossV3(c, d, s, s, gate_m=fgr_gate_m, ctx_mode=fgr_ctx,
                               residual=fgr_residual, skip_channels=sk,
                               # agg 的横向投影吃上一级 ctx，通道数按解码通道表取，
                               # 不能假定 C//2（2026-11-30 修复 SPARC-v3-agg 首跑崩溃）
                               prev_channels=(config.decoder_channels[i + 1]
                                              if i + 1 < len(config.decoder_channels)
                                              else None))
                    for i, (c, d, s, sk) in enumerate(zip(config.decoder_channels, deep_chs,
                                                          (28, 56, 112, 224), sk_chs))])
            elif self.fgr_cross:
                # FGR-Cross：hf 取 skip、lf 取解码支（DecoderCupBDFR 里 up 与 skip 在
                # concat 前已合流，forward 只能给出 skip；lf 退化为取自融合后 x 的 LL，
                # 语义低频仍主要由解码支携带，见 networks/fgr.py 的 FGRCross 说明）
                from .fgr import FGRCross
                sk_chs_x = (config.skip_channels[0], config.skip_channels[1],
                            config.skip_channels[2], config.decoder_channels[3])
                self.decoder.fgr_all = nn.ModuleList([
                    FGRCross(c, s, s, mode=fgr_mode, diff=fgr_cross_diff,
                             skip_channels=sk, require_skip=(i < config.n_skip),
                             band=fgr_band)
                    for i, (c, s, sk) in enumerate(zip(config.decoder_channels,
                                                       (28, 56, 112, 224), sk_chs_x))])
            else:
                from .fgr import FGR
                # fgr_mode：whole = 单核改写 [hf,lf]（原 FGR）；band = 双零核并联分带（FBGR）
                self.decoder.fgr_all = nn.ModuleList([
                    FGR(c, s, s, mode=fgr_mode, band=fgr_band)
                    for c, s in zip(config.decoder_channels, (28, 56, 112, 224))])
        if fgr and fgr_pos == 'enc':
            from .fgr import FGR
            # 编码器四级实际形状（同 fdf_fem 注释）：root 112²/64 → block1 55²/256
            # （padding hack 在挂载点之后）→ block2 28²/512 → block3 14²/1024。
            # 模块挂在 hybrid_model 上，forward 里 inline 改写（见 ResNetV2.forward）。
            hm = self.transformer.embeddings.hybrid_model
            hm.fgr_enc = nn.ModuleList([
                FGR(c, hh, ww, mode=fgr_mode, band=fgr_band)
                for c, hh, ww in ((64, 112, 112), (256, 55, 55), (512, 28, 28), (1024, 14, 14))])
        if brp:
            # --brp（2026-11-18）：编码器分带重投影，位置消融（浅 1,2 / 深 3,4 / 四级 / +跨级门）。
            # 只把「分带→拼接→1×1 重投影→零初始化残差」搬到编码器——这是 R50 上唯一有正证据
            # 的形态（解码器 DDBE 四级 +0.435 / 单尺度拉普拉斯 +0.506，plain 对照仅 +0.060）；
            # 编码器侧此前的门控回注全负（FGR enc −1.64）。形状同 fgr_enc（padding hack 前 55²）。
            from .band_reproject import EncoderBandStack
            hm = self.transformer.embeddings.hybrid_model
            levels = tuple(int(v) for v in
                           str(brp_levels).replace(' ', '').split(',') if v != '')
            hm.brp_enc = EncoderBandStack(
                ((64, 112, 112), (256, 55, 55), (512, 28, 28), (1024, 14, 14)),
                levels, use_gate=brp_gate, control=brp_control)
        if fd_mfea or fd_fgbr:
            from .freqdino import MFEA, FGBR
            # 四级全挂：每级一个独立实例，通道跟着解码器分级走
            if fd_mfea:
                self.decoder.fd_mfea = nn.ModuleList(
                    [MFEA(c) for c in config['decoder_channels']])
            if fd_fgbr:
                self.decoder.fd_fgbr = nn.ModuleList(
                    [FGBR(c) for c in config['decoder_channels']])
        if edge_fusion:
            # 最后再挂 R-GEF：消耗 RNG 在所有基础权重之后，同 seed 与基线逐位对齐
            self.decoder.attach_edge_fusion(edge_gate, init_gamma=edge_gamma, kind=edge_kind,
                                            depth=edge_depth)
        self.hr_head = None
        if head_hr:
            # 最后创建：RNG 消耗在全部基础权重之后，同 seed 与基线逐位对齐
            self.hr_head = FullResEvidenceHead(config['decoder_channels'][-1],
                                               config['n_classes'])
        # 边缘监督分支（共享编码器 + 独立的对称边缘解码器：第二个 DecoderCup +
        # 2 类分割头）+ 最后创建，保证同 seed 的基础权重与不挂载版本逐位对齐。
        self.edge_dec = None
        self.edge_head = None
        if edge_branch:
            edge_cfg = copy.deepcopy(config)
            edge_cfg['n_classes'] = 2
            self.edge_dec = DecoderCup(edge_cfg)
            self.edge_head = SegmentationHead(
                in_channels=edge_cfg['decoder_channels'][-1],
                out_channels=2, kernel_size=3)
        # edge_fuse：把边缘概率以零初始化标量 γ 残差加到主解码器输出特征上。
        # γ=0 时与不注入逐位一致，是否采用边缘证据交给训练自己决定。
        self.edge_fuse_scale = (nn.Parameter(torch.zeros(1))
                                if edge_fuse == "add" and edge_branch else None)
        # 连续界面表示：SDF 头挂在主解码器输出（224²）上。最后创建，保证同 seed 下
        # 基础权重与不挂载版本逐位对齐。
        #   sdf='out'：分割输出改成距离场，掩膜由零水平集给出（logits = ±sharp·sdf）
        #   sdf='aux'：保留分类头作输出，距离场只作辅助监督
        self.sdf_mode = sdf
        self.sdf_head = None
        self.sdf_sharp = 0.5  # logit = sharp·sdf，界面位于 sdf=0，概率斜坡宽约 ±2/ sharp px
        if sdf != "none":
            self.sdf_head = SDFHead(config['decoder_channels'][-1], tau=float(sdf_tau))
        # 多尺度深监督头（--ds）：同样最后创建（RNG 对齐），只挂在标准 DecoderCup 上。
        # 通道对应解码 level：56² ← decoder_channels[1]、112² ← decoder_channels[2]。
        self.ds_mode = bool(ds)
        if ds:
            if not isinstance(self.decoder, DecoderCup):
                raise ValueError('--ds 目前只接标准 DecoderCup（--bdfr_v2 1 不支持）')
            dc = list(config['decoder_channels'])
            self.decoder.ds_heads = nn.ModuleDict({
                'h56': nn.Conv2d(dc[1], config['n_classes'], 1),
                'h112': nn.Conv2d(dc[2], config['n_classes'], 1),
            })
        # 解码器 WRMM（2026-11-20）：把 unet_wmren 编码器的 WRDM 镜像搬到 DecoderCup，
        # stride=1 同级精炼，挂在每个解码级（28²/256 → 56²/128 → 112²/64 → 224²/16）
        # 的 DBB 之后（与 fem_dec / fgr_all 同一位置、同一顺序）。最后创建（RNG 对齐）。
        self.dec_wrmm = int(dec_wrmm)
        if self.dec_wrmm:
            if not isinstance(self.decoder, DecoderCup):
                raise ValueError('--dec_wrmm 目前只接标准 DecoderCup（--bdfr_v2 1 不支持）')
            from .unet_wmren import WRDM, MLKM
            levels = {1: (0, 1, 2, 3), 2: (2, 3), 3: (3,)}[self.dec_wrmm]
            full = bool(dec_wrmm_mlkm)   # 1 = 完整 WRMM（WRDM → MLKM），0 = 只有 WRDM

            def _blk(c):
                if not full:
                    return WRDM(c, c, wave_op=dec_wrmm_op, stride=1,
                                use_lowfreq=not dec_wrmm_nolf)
                return nn.Sequential(WRDM(c, c, wave_op=dec_wrmm_op, stride=1,
                                          use_lowfreq=not dec_wrmm_nolf), MLKM(c, c))

            self.decoder.dec_wrmm_all = nn.ModuleList([
                _blk(c) if i in levels else nn.Identity()
                for i, c in enumerate(config['decoder_channels'])])

    def forward(self, x):
        x_in = x  # HF 支要从 repeat 之前的 1 通道原图派生高频图
        if x.size()[1] == 1:
            if self.edge_in:
                # 第 4 通道：边缘图（默认 wavelet 高频重建，LL 置零），与原图同分辨率
                x = torch.cat([x.repeat(1, 3, 1, 1),
                               build_edge_map(x, self.edge_op)], dim=1)
            else:
                x = x.repeat(1,3,1,1)
        x, attn_weights, features = self.transformer(x)  # (B, n_patch, hidden)
        if self.hf_net is not None:
            # GobletNet 式逐级融合，浅→深：det 被 FAM 重标定后继续下采样（贴官方
            # 「FA 后特征继续进下一层」），fa 顺序 [(112²), (56²), (28²)]
            hf_img = build_hf_image(x_in[:, :1], lf_weight=self.hf_lambda)
            det = self.hf_net.stem(hf_img)                       # 32@112
            fa = []
            for i in range(3):
                sem, det = self.hf_fams[i](features[2 - i], det)
                fa.append((sem, det))
                if i < 2:
                    det = self.hf_net.downs[i](det)
            # skip = x1_fa + inject(x2_fa)（inject 零初始化，恒等起步）
            features = [fa[2][0] + self.hf_inject[2](fa[2][1]),   # 512@28
                        fa[1][0] + self.hf_inject[1](fa[1][1]),   # 256@56
                        fa[0][0] + self.hf_inject[0](fa[0][1])]   # 64@112
        x_enc = x  # 编码器输出 (B, n_patch, hidden)，供边缘分支复用
        edge = None
        if self.edge_dec is not None:
            # 边缘分支与主分割共享同一份编码特征（瓶颈 + R50 三级 skip），
            # 但走独立的第二个解码器，输出 2 类边缘 logits（背景 / 边缘带）
            edge = self.edge_head(self.edge_dec(x_enc, features))
        x = self.decoder(x, features)
        ds_aux = None
        if isinstance(x, tuple):
            # FDS / 多尺度深监督：解码器额外返回辅助 logits 列表 [(logits, w), ...]
            x, ds_aux = x
        if self.edge_fuse_scale is not None:
            # 边缘概率（第 1 类）按标量 γ 残差注入主路解码特征；γ=0 起步
            e = torch.softmax(edge, dim=1)[:, 1:2]
            e = F.interpolate(e, size=x.shape[-2:], mode="bilinear", align_corners=False)
            x = x + self.edge_fuse_scale * e
        logits = self.segmentation_head(x)
        if self.hr_head is not None:
            # 224² 级补原图全分辨率证据（I/5×5 均值/21×21 均值/9×9 局部标准差）
            logits = logits + self.hr_head(x, x_in[:, :1])
        sdf = None
        if self.sdf_head is not None:
            sdf = self.sdf_head(x)
            if self.sdf_mode == 'out':
                # 输出即距离场：两类 logit 只承载 sdf，掩膜 = sdf > 0（零水平集），
                # 事件位置是连续的，不存在 argmax 的整像素量化。
                logits = torch.cat([-self.sdf_sharp * sdf,
                                    self.sdf_sharp * sdf], dim=1)
        if edge is not None or sdf is not None or ds_aux is not None:
            out = {"out": logits}
            if edge is not None:
                out["edge"] = edge
            if sdf is not None:
                out["sdf"] = sdf
            if ds_aux is not None:
                out["aux"] = ds_aux
            return out
        return logits

    def load_from(self, weights):
        with torch.no_grad():

            res_weight = weights
            self.transformer.embeddings.patch_embeddings.weight.copy_(np2th(weights["embedding/kernel"], conv=True))
            self.transformer.embeddings.patch_embeddings.bias.copy_(np2th(weights["embedding/bias"]))

            self.transformer.encoder.encoder_norm.weight.copy_(np2th(weights["Transformer/encoder_norm/scale"]))
            self.transformer.encoder.encoder_norm.bias.copy_(np2th(weights["Transformer/encoder_norm/bias"]))

            posemb = np2th(weights["Transformer/posembed_input/pos_embedding"])

            posemb_new = self.transformer.embeddings.position_embeddings
            if posemb.size() == posemb_new.size():
                self.transformer.embeddings.position_embeddings.copy_(posemb)
            elif posemb.size()[1]-1 == posemb_new.size()[1]:
                posemb = posemb[:, 1:]
                self.transformer.embeddings.position_embeddings.copy_(posemb)
            else:
                logger.info("load_pretrained: resized variant: %s to %s" % (posemb.size(), posemb_new.size()))
                ntok_new = posemb_new.size(1)
                if self.classifier == "seg":
                    _, posemb_grid = posemb[:, :1], posemb[0, 1:]
                gs_old = int(np.sqrt(len(posemb_grid)))
                gs_new = int(np.sqrt(ntok_new))
                print('load_pretrained: grid-size from %s to %s' % (gs_old, gs_new))
                posemb_grid = posemb_grid.reshape(gs_old, gs_old, -1)
                zoom = (gs_new / gs_old, gs_new / gs_old, 1)
                posemb_grid = ndimage.zoom(posemb_grid, zoom, order=1)  # th2np
                posemb_grid = posemb_grid.reshape(1, gs_new * gs_new, -1)
                posemb = posemb_grid
                self.transformer.embeddings.position_embeddings.copy_(np2th(posemb))

            # Encoder whole
            for bname, block in self.transformer.encoder.named_children():
                for uname, unit in block.named_children():
                    unit.load_from(weights, n_block=uname)

            if self.transformer.embeddings.hybrid:
                # stem 首层：预训练是 3 通道，edge_in 时是 4 通道 → 新增通道零填充
                conv_w = np2th(res_weight["conv_root/kernel"], conv=True)
                tgt = self.transformer.embeddings.hybrid_model.root.conv.weight
                if conv_w.shape[1] != tgt.shape[1]:
                    pad = torch.zeros(tgt.shape[0], tgt.shape[1] - conv_w.shape[1],
                                      *conv_w.shape[2:])
                    conv_w = torch.cat([conv_w, pad], dim=1)
                tgt.copy_(conv_w)
                gn_weight = np2th(res_weight["gn_root/scale"]).view(-1)
                gn_bias = np2th(res_weight["gn_root/bias"]).view(-1)
                self.transformer.embeddings.hybrid_model.root.gn.weight.copy_(gn_weight)
                self.transformer.embeddings.hybrid_model.root.gn.bias.copy_(gn_bias)

                for bname, block in self.transformer.embeddings.hybrid_model.body.named_children():
                    for uname, unit in block.named_children():
                        unit.load_from(res_weight, n_block=bname, n_unit=uname)

CONFIGS = {
    'ViT-B_16': configs.get_b16_config(),
    'ViT-B_32': configs.get_b32_config(),
    'ViT-L_16': configs.get_l16_config(),
    'ViT-L_32': configs.get_l32_config(),
    'ViT-H_14': configs.get_h14_config(),
    'R50-ViT-B_16': configs.get_r50_b16_config(),
    'R50-ViT-L_16': configs.get_r50_l16_config(),
    'testing': configs.get_testing(),
}


