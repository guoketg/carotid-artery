import argparse
import logging
import os
import random
import sys
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from networks.vit_seg_modeling import VisionTransformer as ViT_seg
from networks.vit_seg_modeling import CONFIGS as CONFIGS_ViT_seg
from trainer import trainer_synapse
from utils import shorten_dir_path, makedirs_long

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str,
                    default=None, help='root dir for data；留空用数据集默认（Carotid 为 E:\\mkl\\code\\datasets\\Carotid2D）')
parser.add_argument('--dataset', type=str,
                    default='Carotid', help='experiment_name')
parser.add_argument('--subset', type=str,
                    default='SPARC', choices=['SPARC', 'Zhongnan', 'ArPlaqSegm1'],
                    help='carotid subset；ArPlaqSegm1 = 论文公开数据集（scripts/prepare_arplaq.py 转换）')
parser.add_argument('--num_workers', type=int, default=1, help='dataloader workers, keep 1 on Windows')
parser.add_argument('--eval_test_every', type=int, default=5,
                    help='evaluate test set every N epochs to draw the epoch-vs-metric curve (0=off)')
parser.add_argument('--list_dir', type=str,
                    default='', help='list dir；留空用数据集默认，传 ./lists/lists_Carotid_dev 即快筛子集')
parser.add_argument('--num_classes', type=int,
                    default=2, help='output channel of network')
parser.add_argument('--max_iterations', type=int,
                    default=30000, help='maximum epoch number to train')
parser.add_argument('--max_epochs', type=int,
                    default=200, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int,
                    default=8, help='batch_size per gpu')
parser.add_argument('--grad_accum', type=int, default=1,
                    help='梯度累积步数；等效 batch = batch_size * grad_accum（显存进入换页区时用）')
parser.add_argument('--fusion', type=str, default='none', choices=['none', 'se', 'cross'],
                    help='feature fusion between main and wavelet branch')
parser.add_argument('--arch', type=str, default='baseline',
                    choices=['baseline', 'dual', 'split', 'unet', 'xnet', 'gobletnet',
                             'wmren', 'ccfr', 'fdfunet', 'weaveseg', 'unetpp', 'deeplabv3p',
                             'pvtbdfr', 'swinunet', 'segnetunet'],
                    help='baseline = R50 + DecoderCup【默认 ResNet50 宿主，须显式写 --vit_layers 0】；'
                         '--vit_layers>=1 即完整 TransUNet【已封存，需 --allow_legacy_tu 1】/ '
                         'dual = 双骨干交错 + 四级双向融合 (D11) / '
                         'split = 局部(R50)与全局(ViT-B/16)彻底分离、14² 单点融合 / '
                         'unet = 纯卷积复现网络（独立训练，与 baseline 互不混用）/ '
                         'xnet = XNet（ICCV 2023）小波低/高频双支复现 / '
                         'gobletnet = GobletNet（TMI 2024）语义+HF 双编码器复现 / '
                         'ccfr = ESWA-D-25-34301 两阶段复现（EA-Net + rectified flow 精修）/ '
                         'fdfunet = Neural Networks 2024 多尺度频率滤波网络复现（UNet* + DRDAC + FEM）/ '
                         'unetpp = Zhou et al. 2018 UNet++ 嵌套密集跳连复现（不含深度监督）/ '
                         'deeplabv3p = TorchVision ResNet50 主干 DeepLabv3+ 复现（ImageNet 预训练）')
parser.add_argument('--unet_style', type=str, default='plain', choices=['plain', 'res'],
                    help='--arch unet 的宿主拓扑（2026-11-21 起默认 plain）：'
                         'plain = 标准 U-Net（MaxPool + 纯双卷积 + 双线性上采样 + 1×1 降维，'
                         '原版 64→1024 通道，28.95 M）；'
                         'res = 旧的残差版（stride-2 卷积 + BasicBlock + 1024 瓶颈，60.30 M），'
                         '只为复现 2026-11-21 之前的历史读数保留')
parser.add_argument('--unet_base', type=int, default=64,
                    help='--arch unet --unet_style plain 的起始通道数：64 = 原版 U-Net（28.95 M），'
                         '32 = 与同组研究生 PlainUNet 同构（7.24 M，交叉核对用）')
parser.add_argument('--enc_conv', type=str, default='std', choices=['std', 'dma', 'dmadr', 'pwres', 'drdac', 'dmadr_noinner', 'dmadr_nofuse', 'dmadr_iso', 'dmadr_r14', 'dmadr_iso14'],
                    help='--arch unet --unet_style plain 的编码器卷积替换：std = 原版 3×3；'
                         'dma = 标准 3×3 主路 + 方向性多尺度空洞（纵/横 3×1、1×3，rate=1/2/4）'
                         '逐深度残差支路，1×1 投影零初始化故初始等价于标准卷积；'
                         'dmadr = DRDAC 双残差骨架（内残差 + concat 外融合）× DMA 方向支路，'
                         '属结构替换、初始不等价；FCCF（--fgr）与解码器不动')
parser.add_argument('--dec_conv', type=str, default='std', choices=['std', 'dma', 'dmadr'],
                    help='同上，替换解码器四个上采样块内的双卷积；FCCF 不动')
parser.add_argument('--allow_legacy_tu', type=int, default=0,
                    help='【默认禁用】1 = 解禁完整 TransUNet（--arch baseline 且 --vit_layers>=1，含 12 层 ViT），'
                         '只允许为复现历史读数而开。2026-11-17 口径修订：--arch baseline --vit_layers 0'
                         '（R50 + DecoderCup）是默认 ResNet50 宿主，不受此开关限制；'
                         '另一个默认骨干 = --arch unet（from scratch）。见 CLAUDE.md 第 18/20 条')
parser.add_argument('--levels', type=str, default='1,2,3,4',
                    help='dual 融合接点：1=112²/64, 2=56²/256, 3=28²/512, 4=14²/768')
parser.add_argument('--fuse_op', type=str, default='auto',
                    choices=['auto', 'window', 'global', 'gate', 'concat', 'deform', 'aff', 'frc', 'frc_s'],
                    help='auto = 112/56 窗内 + 28/14 全局；deform = 可变形大核；aff = MS-CAM；'
                         'frc = Syn-Net FrCFusion（DCT 频率通道注意力 + 空间支）；'
                         'frc_s = 严格版（单层 Linear 通道权重、空间支无 ReLU、纯残差）')
parser.add_argument('--window', type=int, default=8, help='112² 接点的窗口边长')
parser.add_argument('--dk_ratio', type=int, default=2, help='注意力 d_k = C / dk_ratio')
parser.add_argument('--bidir', type=int, default=1, help='1 = 双向融合；0 = 只侧→主（R7 对照）')
parser.add_argument('--cross_scale', type=int, default=0, help='1 = 加 14²→28²→56²→112² 跨尺度回流')
parser.add_argument('--side_pretrained', type=int, default=1, help='1 = 侧路复用 ImageNet21k R50 权重')
parser.add_argument('--tag', type=str, default='', help='输出目录附加后缀，用于区分同类实验')
parser.add_argument('--heads', type=int, default=4, help='attention heads of WGA')
parser.add_argument('--n_gpu', type=int, default=1, help='total gpu')
parser.add_argument('--deterministic', type=int,  default=1,
                    help='whether use deterministic training')
parser.add_argument('--base_lr', type=float,  default=0.01,
                    help='segmentation network learning rate')
parser.add_argument('--img_size', type=int,
                    default=224, help='input patch size of network input')
parser.add_argument('--seed', type=int,
                    default=1234, help='random seed')
parser.add_argument('--n_skip', type=int,
                    default=3, help='using number of skip-connect, default is num')
parser.add_argument('--vit_name', type=str,
                    default='R50-ViT-B_16', help='select one vit model')
parser.add_argument('--vit_layers', type=int, default=12,
                    help='ViT 编码器层数；0 = 去掉全局 Transformer 段（纯 R50 局部支拆支实验 L）')
parser.add_argument('--no_pretrain', type=int, default=0,
                    help='1 = 跳过 ImageNet21k 权重加载（仅 baseline）：R50/ViT 全部随机初始化，'
                         '用于把「R50 结构」与「ImageNet 预训练」两个因素拆开（§1.13）')
parser.add_argument('--vit_patches_size', type=int,
                    default=16, help='vit_patches_size, default is 16')
parser.add_argument('--main_input', type=str, default='raw', choices=['raw', 'll'],
                    help='dual 主路输入：raw = 原图复制 3 通道（现状）；ll = 小波 LL 低频近似图（XNet 式低频/高频双流，高频全在侧路）')
parser.add_argument('--ddbe', type=int, default=0,
                    help='1~3 = 解码器第 N 级输出（28/56/112/224，level3=112×112/64ch）挂 BDFR-Net 式 DDBE；'
                         '4 = 四级全挂 DDBE×4（BDFR-Net 完整版）；0 = 关（仅 baseline）')
# ---- BDFR-Net（3612 Submission）忠实复现：v2 解码器（Eq.1–6） ----
parser.add_argument('--bdfr_v2', type=int, default=0,
                    help='1 = 换成 BDFR-Net 忠实解码器（DDBE×4，skip 融合固定 concat；仅 --arch baseline，'
                         '与 --ddbe 互斥）')
parser.add_argument('--bdfr_ddbe', type=int, default=1,
                    help='--bdfr_v2 1 时是否启用 DDBE 块；论文 Eq.1 里 ECA 是 DDBE 的第一步，'
                         '两者绑定（0 = DDBE 与 ECA 一起去掉，只剩 concat 解码器）')
parser.add_argument('--bdfr_wave_op', type=str, default='haar', choices=['haar', 'lapf'],
                    help='--bdfr_v2 1 时 DDBE 内 HF/LF 的分解基：haar（论文原版）/ '
                         'lapf（全分辨率拉普拉斯卷积，跳过 Eq.3 的转置卷积，'
                         '必须配 --bdfr_nolf 1）')
parser.add_argument('--bdfr_nolf', type=int, default=0,
                    help='--bdfr_v2 1 时去掉 Eq.4 的低频支（LL 不参与，Eq.6 退化为 HF⊕CTX）；'
                         '2026-11-24 起本项目低频一律去掉，正式臂默认 1')
parser.add_argument('--ddbe_nolf', type=int, default=0,
                    help='--ddbe N 时去掉 DDBE 的 LF 支（lf_in/lf_bn/lf_ca 不建，fuse 3C→2C），'
                         '与 --dec_wrmm_nolf 同口径；2026-11-24 起本项目低频一律去掉')
parser.add_argument('--ffusion', type=int, default=0,
                    help='1 = 解码器每个 skip 融合点换成 FreqFusion（NeurIPS 2024，'
                         'ALPF+offset+AHPF，Eq.6–13；--arch baseline 或标准 U-Net，'
                         '不与 --bdfr_v2 同开）')
parser.add_argument('--pvt_pretrained', type=int, default=1,
                    help='--arch pvtbdfr 时是否加载 PVTv2-B2 的 ImageNet 预训练权重（1 默认）')
parser.add_argument('--pvt_acam', type=int, default=1,
                    help='--arch pvtbdfr 时 skip 上是否启用 ACAM（1 默认，原文设置）')
parser.add_argument('--optim', type=str, default='sgd', choices=['sgd', 'adamw', 'adam'],
                    help='sgd = 项目历次口径（momentum 0.9 + poly）；adamw = 论文口径（恒定 lr，wd 1e-4）；'
                         'adam = FDFUNet 论文口径（Adam lr 1e-4 + cosine 退火到 1e-5，按 epoch）')
parser.add_argument('--wd', type=float, default=0.0,
                    help='AdamW 的 weight_decay；对齐同组研究生配置时为 0（历史 BDFR 臂是 1e-4）')
parser.add_argument('--clip_grad', type=float, default=0.0,
                    help='梯度裁剪 max_norm；0 = 不裁剪（默认，保持既有实验口径）。对齐口径要求 10.0')
parser.add_argument('--sched', type=str, default='poly', choices=['poly', 'cosine', 'const'],
                    help='学习率调度：poly = 既有 SGD 口径 (1-iter/max)^0.9；cosine = A0 口径退火到 --min_lr；'
                         'const = 恒定 lr（AdamW 论文口径的默认行为）')
parser.add_argument('--min_lr', type=float, default=1e-6, help='cosine 退火的下界（A0 为 1e-6）')
parser.add_argument('--a0_prep', type=int, default=0,
                    help='1 = A0 口径数据链：先 scipy zoom(order=1 双线性) resize 到 224，再 1%%~99%% 分位 '
                         'min-max 到 [0,1]；温和增强（hflip .5/vflip .2/±10°仿射 .4/gamma .5/轻对比度 .25）。'
                         '0 = 既有口径')
parser.add_argument('--recipe', type=str, default='', choices=['', 'a0'],
                    help='a0 = 一条命令点亮同组研究生 A0 训练口径（adamw/wd0.01/cosine/clip1.0/'
                         'bce_dice_sum/100ep/a0_prep）；命令行里显式给过的项优先')
parser.add_argument('--select_val', type=int, default=0,
                    help='1 = 启用验证集 best-val 选模（要求 lists/<subset>/val.txt 存在），'
                         '训练中逐 epoch 算 val Dice，最好的一轮存 best_model.pth，测试前载入。'
                         '0 = 既有行为（末轮权重直接测）')
parser.add_argument('--align_proto', type=int, default=0,
                    help='1 = 对齐同组研究生 UNet 复现口径的数据管线：1%%~99%% 分位 min-max 到 [0,1]，'
                         'cv2.INTER_CUBIC 缩放到 224（mask 最近邻后二值化），再做强增强'
                         '（水平翻转/±30° 旋转+缩放+平移/亮度对比度/gamma/CLAHE/模糊锐化/高斯噪声/偏置场）。'
                         '0 = 既有口径（augment → z-score → scipy zoom order=3），默认不变')
parser.add_argument('--gamma_aug', type=int, default=0,
                    help='1 = 训练集加 gamma 扰动（论文 augmentation 之一，默认关以保持既有实验口径）')
parser.add_argument('--scale_jitter', type=float, default=0.0,
                    help='训练期随机尺度抖动幅度（如 0.15 = 0.85~1.15 倍，0 关闭）')
parser.add_argument('--asr', type=int, default=0,
                    help='1 = unet 解码器前三级（28²/56²/112²）把 up_conv 换成 WeaveSeg ICCV 2025 的 '
                         'ASR 自适应光谱细节精炼（cat + DBB 结构不变）')
parser.add_argument('--weave_asr', type=int, default=1,
                    help='weaveseg：1 = 启用 ASR（解码器各级把 up+cat+DBB 换成 1×1+ASR）；'
                         '0 = 该级回到 U-Net 的 up+cat+DBB')
parser.add_argument('--weave_icw', type=int, default=1,
                    help='weaveseg：1 = 末端接 ICW（T 次迭代的对比编织）；0 = 只用上下文头')
parser.add_argument('--weave_iters', type=int, default=3,
                    help='weaveseg：ICW 迭代次数 T（论文 Table 2 最优为 3）')
parser.add_argument('--weave_k', type=int, default=7,
                    help='weaveseg：ICW 对比注意力的局部窗口边长 K（论文只写 K×K，未给数值）')
parser.add_argument('--weave_asr_levels', type=str, default='0,1,2,3',
                    help='weaveseg：启用 ASR 的解码层级，逗号分隔；0=28²/512 1=56²/256 '
                         '2=112²/128 3=224²/64（显存不足时可去掉 3）')
parser.add_argument('--domain_loss', type=int, default=0,
                    help='1 = 颈动脉超声领域适配损失：边界带加权 CE + clDice + 面积一致性 '
                         '（替代原 0.5CE+0.5Dice：0.5*ce_bw + 0.5*dice + 0.3*(1-clDice) + 0.05*area）')
parser.add_argument('--dl_lambda', type=float, default=3.0,
                    help='领域损失：边界带加权系数 λ（权重 1+λ·band），扫参用')
parser.add_argument('--dl_radius', type=int, default=2,
                    help='领域损失：边界带宽 ±radius 像素')
parser.add_argument('--dl_area_w', type=float, default=0.05,
                    help='领域损失：面积一致性项权重（压 DeltaArea）')
parser.add_argument('--dl_far_w', type=float, default=0.1,
                    help='领域损失：远处假阳性项权重（压 HD 尾部）')
parser.add_argument('--dl_margin', type=int, default=10,
                    help='领域损失：远处假阳性的 GT 膨胀 margin（像素）')
parser.add_argument('--far_w', type=float, default=0.1,
                    help='损失 A(farfp)：远处假阳性项权重（单独归因 HD 尾部，不叠边界带加权）')
parser.add_argument('--bl_w', type=float, default=5.0,
                    help='--loss boundary 的 Kervadec 边界项权重。默认 5.0 = 按初始量级标定：'
                         '离线上 L_B≈0.07（GT 距离图按边长归一）而 0.5CE+0.5Dice≈0.7，'
                         'w=5 使该项与 Dice 同量级；论文原文用 α 由 0 递增的调度，'
                         '本项目无调度机制，改用固定等量级权重，不做扫参')
parser.add_argument('--bl_base', type=str, default='ce_dice', choices=['ce_dice', 'bce_dice_sum'],
                    help='--loss boundary 的基础项口径。ce_dice = 0.5CE+0.5Dice（历史 200ep 口径）；'
                         'bce_dice_sum = A0 基线（BCE+Dice 各 1.0）。'
                         '2026-11-27 新增：A0 上跑 Boundary 必须用 bce_dice_sum，'
                         '否则主项只有基线一半、边界项相对权重翻倍，不能与 A0 基线单变量对比')
parser.add_argument('--bl_sched', type=str, default='const', choices=['const', 'linear', 'cosine'],
                    help='Boundary 项动态权重（2026-11-27，导师要求「起始小、末段大」）：'
                         'const = 全程 --bl_w1（历史口径）；linear/cosine = 从 --bl_ramp_start 起、'
                         '在 --bl_ramp_frac 比例的 epoch 内由 --bl_w0 升到 --bl_w1')
parser.add_argument('--bl_w0', type=float, default=0.0,
                    help='--bl_sched linear/cosine 的起始权重（占 epoch 比例 0 = 纯区域损失起步）')
parser.add_argument('--bl_w1', type=float, default=5.0,
                    help='--bl_sched linear/cosine 的末端权重；const 下与 --bl_w 等价')
parser.add_argument('--bl_ramp_start', type=float, default=0.0,
                    help='权重开始上升的 epoch 比例（0~1，0 = 第一轮就升）')
parser.add_argument('--bl_ramp_frac', type=float, default=0.7,
                    help='权重从 w0 升到 w1 所占的 epoch 比例（0~1，0.7 = 第 70%% 处到满权）')
parser.add_argument('--far_margin', type=int, default=10,
                    help='损失 A(farfp)：远处假阳性的 GT 膨胀 margin（像素）')
parser.add_argument('--bnd_eps', type=float, default=0.25,
                    help='损失 C(bndsoft)：边界带软化强度 eps∈[0,0.5]，前景目标 (1-eps,eps)；'
                         '0=退化为硬标签，0.5=带内目标恒为 (0.5,0.5)')
parser.add_argument('--bnd_radius', type=int, default=1,
                    help='损失 C(bndsoft)：边界带半径（像素，1 = 3x3 内外环）')
parser.add_argument('--cbw_lambda', type=float, default=3.0,
                    help='--loss bw_ce_dice / --rhd_base bw_ce_dice 的边界带 CE 加权系数 λ'
                         '（权重 1+λ·band；2026-12-01，split 之上验损失用）')
parser.add_argument('--cbw_radius', type=int, default=2,
                    help='--cbw_lambda 的边界带宽 ±radius 像素')
parser.add_argument('--fds', type=int, default=0,
                    help='1 = Syn-Net Flux Deep Supervision：解码器 14²/28²/56² 三级辅助监督 '
                         '(0.2/0.3/0.5)，辅助 logits 上采样到 GT 分辨率算损失；仅 dual/split')
parser.add_argument('--loss', type=str, default='ce_dice',
                    choices=['ce_dice', 'ce_dice46', 'ce_dice_unc', 'weave5', 'weave4',
                             'bce_wiou', 'bce_iou_dice', 'focal', 'tversky', 'boundary',
                             'mom', 'bdice', 'bdou', 'skelrecall', 'farfp', 'bndsoft', 'cvartail', 'rhd', 'rhdcvar', 'sw',
                             'bce_dice', 'bce_dice_sum', 'bw_ce_dice', 'otbl',
                             'otblu', 'otblv', 'otblsb', 'otblhd', 'cahl', 'surfdice', 'mmd', 'actcont',
                             'bures', 'mw1', 'chamfer', 'cpd', 'singr', 'dna', 'hdnext',
                             'marzola', 'tailcvar'],
                    help='ce_dice = 0.5CE+0.5Dice（§0 口径）；ce_dice46 = 论文 Eq.(14) 的 0.4CE+0.6Dice；'
                         'ce_dice_unc = Kendall 同方差不确定性加权 CE+Dice（初值等价 0.5/0.5，额外对照）；'
                         'weave5 = WeaveSeg Eq.(12) 五项损失 1.0Mask+0.5L_fg+0.5L_bg+0.3L_tri+1.0L_uncert；'
                         'weave4 = 同上但 λ_uncert=0（单变量判断不确定项）；'
                         'bce_wiou = Syn-Net 的 mean(BCE+wIoU)；'
                         'bce_iou_dice = FDFUNet 论文 Eq.(6) 的 0.5BCE+0.5IoU+Dice；'
                         'focal = 0.5Focal+0.5Dice；tversky = Tversky(0.3/0.7)；'
                         'boundary = 0.5CE+0.5Dice+bl_w·Boundary（Kervadec 距离图加权，'
                         'bl_w 默认 5.0 按初始量级标定；均为 §0 其余口径不变）；'
                         'farfp = 0.5CE+0.5Dice+far_w·远处假阳性（对准 HD 尾部）；'
                         'bndsoft = 边界带软标签 CE + 硬 Dice（降低低可分辨带的监督强度）；'
                         'rhd = 0.5CE+0.5Dice+rhd_w·区域 Hausdorff 距离项（#82，对两侧距离剖面回传）；'
                         'mom = A0 基础项 + mom_w·全局形状矩匹配（面积/质心/二阶矩，2026-11-27）；'
                         'bdice = A0 基础项 + bdice_w·容差带边界 Dice（只在 GT 轮廓 tau 带内算，'
                         'boundary-IoU 软版，2026-11-27）；'
                         'bdou = A0 基础项 + bdou_w·B-DoU（Sun et al., MICCAI 2023，'
                         '(G∪P−G∩P)/(G∪P−α·G∩P)，α 由目标尺寸自适应，2026-12-09）；'
                         'skelrecall = A0 基础项 + skelrecall_w·Skeleton Recall（Kirchhoff et al., '
                         'ECCV 2024，GT 管道骨架的 soft recall，2026-12-09）；'
                         'bw_ce_dice = A0 基础项 + GT 边界带加权 CE（--cbw_lambda/--cbw_radius，2026-12-01）')
parser.add_argument('--sw_mode', type=str, default='', choices=['', 'echo', 'cnr', 'both',
                    'cluster_slice', 'cluster_patient'],
                    help='配合 --loss sw：样本级损失权重的来源。'
                         'echo = 低回声 1.2 / 高回声 0.8（train 上 rel_echo 一维 k-means 二分）；'
                         'cnr = 边界低对比度 1.2 / 高对比度 0.8（train 三分位）；'
                         'both = 两者相乘后 clip 到 [0.6, 1.8]；'
                         'cluster_slice / cluster_patient = 二维特征 [rel_echo, cnr] 的 k-means 二分，'
                         '低回声簇 1.5 / 高回声簇 0.5（簇内同权；patient 版整例共用权重）')
parser.add_argument('--sw_file', type=str, default='',
                    help='样本权重表路径；默认 logs/analysis/sample_weights_<subset>_<sw_mode>.csv')
parser.add_argument('--tl_w', type=float, default=0.1,
                    help='cvartail 的尾部项权重；与 0.5CE+0.5Dice 同量级')
parser.add_argument('--tl_q', type=float, default=0.1,
                    help='cvartail 的 CVaR 分位比例（0.1 = 最差 10%% 像素；1.0 退化为均值型）')
parser.add_argument('--tl_area_w', type=float, default=0.05,
                    help='cvartail 的面积一致性项权重（对齐预测与标签的前景面积，抑制 DeltaArea 漂移）')
parser.add_argument('--tl_base', type=str, default='ce_dice', choices=['ce_dice', 'bce_dice_sum'],
                    help='cvartail 的基础项口径（2026-11-29）：ce_dice = 历史 0.5CE+0.5Dice；'
                         'bce_dice_sum = A0 口径（BCE+Dice 各 1.0），用于「A0 基线 → +cvartail」'
                         '单变量对照（与 --rhd_base 同一套处理）')
parser.add_argument('--hyb_w_in', type=float, default=0.65,
                    help='rhdcvar 的窗口内 RHD tail 项权重（默认 0.65：探针 rho_in≈0.37 下约 24 个百分点的梯度份额）')
parser.add_argument('--hyb_w_far', type=float, default=0.07,
                    help='rhdcvar 的窗口外 CVaR 项权重（距离轴 > hyb_iters 的错误，q=hyb_q）')
parser.add_argument('--hyb_iters', type=int, default=16,
                    help='rhdcvar 的距离分界 I（= RHD 的腐蚀步数 = CVaR 的距离偏移），两窗口以 I 为界')
parser.add_argument('--hyb_p', type=float, default=1.0,
                    help='rhdcvar 的窗口内 tail 聚合阶数 p（1 = 误差区均距，越大越贴最远点）')
parser.add_argument('--hyb_q', type=float, default=0.02,
                    help='rhdcvar 的窗口外 CVaR 分位数 q（0.02 ≈ 千像素级 top-k，避开 q=0.1 的边界稀释）')
parser.add_argument('--tc_w_mean', type=float, default=0.5,
                    help='tailcvar 的 per-case RHD 均值项权重（与历史 --rhd_w 0.5 对齐）')
parser.add_argument('--tc_w_tail', type=float, default=1.0,
                    help='tailcvar 的病例级 CVaR 尾部项权重（q=0.2 时 ≈ 对最差 20%% 病例额外加权）')
parser.add_argument('--tc_q', type=float, default=0.2,
                    help='tailcvar 的 CVaR 分位比例（0.2 = 最差 20%% 病例；1.0 退化为均值）')
parser.add_argument('--tc_ema', type=float, default=0.9,
                    help='tailcvar 的 per-case loss EMA 记忆系数（bs=8 时用跨 batch 记忆稳定尾部阈值）')
parser.add_argument('--tc_warmup', type=int, default=10,
                    help='tailcvar 的尾部项预热 epoch 数（前 N 轮只开均值项，避免早期尾部噪声）')
parser.add_argument('--tc_iters', type=int, default=6,
                    help='tailcvar 的 per-case RHD 距离剖面腐蚀步数 I（默认与 split+RHD 的 I6 对齐）')
parser.add_argument('--tc_profile', type=str, default='mean', choices=['mean', 'softmax', 'topk'],
                    help='tailcvar 的逐病例距离剖面：mean = RHD 均值；'
                         'softmax = 逐病例软最大值（贴近 HD 的最远点）；'
                         'topk = 两侧各取最远 k 个像素的均值')
parser.add_argument('--tc_alpha', type=float, default=2.0,
                    help='tailcvar softmax 剖面的温度 alpha（越小越接近 max，默认 2.0）')
parser.add_argument('--tc_topk', type=int, default=64,
                    help='tailcvar topk 剖面的 k（每侧最远 k 个像素）')
parser.add_argument('--rhd_term', type=str, default='sym', choices=['sym', 'ah', 'h'],
                    help='rhd 的组合方式（对应 #82 官方 LAHsymLoss / LAHLoss / LHLoss）：'
                         'sym = 两侧归一化距离能量的均值（论文主用）；'
                         'ah = 两侧取最大；h = 两侧先做 alpha-LogSumExp 再取最大')
parser.add_argument('--rhd_w', type=float, default=0.5,
                    help='rhd 项权重；0.5 使 CE:Dice:HD = 1:1:1（论文 CE 与 HD 项等权）')
parser.add_argument('--rhd_iters', type=int, default=6,
                    help='距离剖面腐蚀次数 I（论文默认 2；本数据 HD 尾部中位约 5.4 px，'
                         'I 即为可感知的最大距离，超过 I 的距离被截断）')
parser.add_argument('--otbl_w', type=float, default=0.05,
                    help='otbl 的边界 OT 项权重（2026-12-02；代价已归一化到 [0,1]）')
parser.add_argument('--otbl_k', type=int, default=256,
                    help='otbl 每侧采样的边界点数（top-k 边界响应）')
parser.add_argument('--otbl_tau', type=float, default=16.0,
                    help='otbl 代价截断距离（像素）；超过 tau 的配对代价饱和为 1')
parser.add_argument('--otbl_eps', type=float, default=0.1,
                    help='otbl Sinkhorn 温度（越小越接近硬匹配）')
parser.add_argument('--otbl_iters', type=int, default=20,
                    help='otbl Sinkhorn 迭代次数')
parser.add_argument('--otbl_spacing_yx', type=float, default=1.0,
                    help='otbl 坐标的纵向/横向物理间距比（U-Net/R50 的 224 网格为 0.665）')
parser.add_argument('--otbl_mass_tau', type=float, default=0.2,
                    help='otblu 的边缘松弛 τ（KL-UOT 缩放指数 τ/(τ+ε)）；越大越接近平衡 OT')
parser.add_argument('--eval_ckpt', type=str, default='',
                    help='仅测试模式：加载该权重跑 test，并对比 原始/最大连通域/填洞 三种后处理')
parser.add_argument('--mmd_w', type=float, default=0.2,
                    help='mmd 边界核两样本距离的权重（与 otbl_w 同量级）')
parser.add_argument('--mmd_sigma', type=float, default=0.1,
                    help='mmd 高斯核带宽（归一化坐标，0.1 约等于 32 像素）')
parser.add_argument('--bures_w', type=float, default=3.0,
                    help='bures 边界均值+协方差损失的权重（初始约为主损失 8%%）')
parser.add_argument('--mw_w', type=float, default=0.5,
                    help='mw1（max-sliced Wasserstein）边界损失的权重（初始约为主损失 5%%）')
parser.add_argument('--bures_mode', type=str, default='both',
                    choices=['both', 'mean', 'cov'],
                    help='bures 消融：both=均值+协方差，mean/cov 单开')
parser.add_argument('--chamfer_w', type=float, default=3.0,
                    help='chamfer 边界点集最近邻距离的权重（非 OT，2026-12-04）')
parser.add_argument('--chamfer_mode', type=str, default='sum',
                    choices=['sum', 'max', 'p2g', 'g2p'],
                    help='chamfer 组合方式：sum=双向和（经典 CD）；max=两侧取最大（贴 HD）；'
                         'p2g/g2p 单边消融')
parser.add_argument('--chamfer_tau', type=float, default=0.0,
                    help='chamfer 距离截断（归一化坐标，0=不截断）')
parser.add_argument('--cpd_w', type=float, default=0.2,
                    help='cpd（GMM 点集配准，非 OT）的权重')
parser.add_argument('--cpd_sigma', type=float, default=0.05,
                    help='cpd 高斯核带宽（归一化坐标，0.05 约 13 像素）')
parser.add_argument('--cpd_outlier', type=float, default=0.1,
                    help='cpd 均匀背景权重（防止远处点把 NLL 拉爆）')
parser.add_argument('--cpd_mode', type=str, default='sym',
                    choices=['sym', 'p2g', 'g2p'],
                    help='cpd 方向：sym=双向平均；p2g/g2p 单边消融')
parser.add_argument('--singr_alpha', type=float, default=2.0,
                    help='SiNGR（MICCAI 2024）SignedFocalLoss 的 α，官方 2.0')
parser.add_argument('--singr_beta', type=float, default=1.0,
                    help='SiNGR SignedFocalLoss 的 β，官方 1.0')
parser.add_argument('--singr_margin', type=float, default=0.5,
                    help='SiNGR 目标图 margin（前景 [m,1]、背景 [-1,-m]），官方 0.5')
parser.add_argument('--singr_lamb', type=float, default=0.5,
                    help='SiNGR 测地代价 1+λ|∇I| 的 λ，官方 0.5')
parser.add_argument('--hd_w', type=float, default=1.0,
                    help='HDNeXt L_CR 相对 Dice/CE 的总权重。原文 Eq.(8) 三项等权（1/1/1），'
                         '默认 1.0 对齐；μ/β/α/η/λ_i 未公开，内部两项由 --hd_curve_w/'
                         '--hd_data_w 按梯度量级校准')
parser.add_argument('--hd_curve_w', type=float, default=0.02,
                    help='L_CR 内部曲率项（TSC）权重。实测（SPARC 训练切片、模拟预测）'
                         '该归一化曲率项的梯度约为 BCE 的 6.9 倍，0.02 使其占约 10–15%%')
parser.add_argument('--hd_data_w', type=float, default=1.0,
                    help='L_CR 内部 RSF 区域拟合项权重。实测其梯度约为 BCE 的 9%%，'
                         '默认 1.0 保持原式量级')
parser.add_argument('--hd_sigma', type=float, default=3.0,
                    help='RSF 高斯核 Kσ 的 σ（像素），原文默认 3')
parser.add_argument('--hd_warmup', type=int, default=5,
                    help='前 N 个 epoch 不加 L_CR（原文"预测稳定后再引入"，未给具体值）')
parser.add_argument('--mz_mode', type=str, default='cdl', choices=['cdl', 'temporal'],
                    help='Marzola（IEEE IUS 2023）：cdl = 只跑公共支撑 Dice（原文报告最优）；'
                         'temporal = GDL→+CDL→+边界项 的动态权重全流程（原文报告劣于 CDL）')
parser.add_argument('--mz_stage1', type=float, default=0.25,
                    help='temporal 模式第一段（仅 GDL）占训练进度的比例；原文 20ep 的第 6 轮 = 0.25')
parser.add_argument('--mz_stage2', type=float, default=0.50,
                    help='temporal 模式第二段（GDL+CDL）的结束比例；原文第 11 轮 = 0.50')
parser.add_argument('--unetpp_ds', type=int, default=0,
                    help='UNet++ 是否启用论文的深度监督（0/1）')
parser.add_argument('--deeplab_os', type=int, default=16,
                    help='DeepLabv3+ 的 output stride（16 或 8）')
parser.add_argument('--hf_lambda', type=float, default=0.3,
                    help='GobletNet HF 图的低频回灌权重 λ（论文最优 0~0.3）')
parser.add_argument('--freqmix', type=int, default=0,
                    help='1 = 训练期批内频域幅度混合（跨中心域泛化，单源不混数据）')
parser.add_argument('--freqmix_ratio', type=float, default=0.1,
                    help='频域混合的低频块边长占比（默认 0.1）')
parser.add_argument('--freqmix_lam', type=float, default=0.5,
                    help='频域幅度混合强度 λ（默认 0.5）')
parser.add_argument('--freqmix_mode', type=str, default='cons', choices=['aug', 'cons', 'both'],
                    help='aug=只用混合图训练；cons=原图监督+混合视角一致性；both=两者都做')
parser.add_argument('--freqmix_cons_w', type=float, default=0.2,
                    help='频域混合一致性项权重（默认 0.2）')
parser.add_argument('--biou_w', type=float, default=0.0,
                    help='Boundary IoU 损失的叠加权重（0 表示不用）')
parser.add_argument('--biou_band', type=int, default=3,
                    help='Boundary IoU 的边界带宽（像素）')
parser.add_argument('--cbdice_w', type=float, default=0.0,
                    help='cbDice（Centerline Boundary Dice, MICCAI 2024）的叠加权重；'
                         '0 = 关闭。损失值为 1+cbdice，落在 [0,1]，与 A0 主损失同量纲相加')
parser.add_argument('--cbdice_iters', type=int, default=10,
                    help='cbDice 形态学软骨架的迭代次数（官方默认 10）')
parser.add_argument('--curv_w', type=float, default=0.0,
                    help='level-set 曲率正则的叠加权重')
parser.add_argument('--norm_w', type=float, default=0.0,
                    help='边界法向一致性损失的叠加权重')
parser.add_argument('--sp_w', type=float, default=0.0,
                    help='星凸/极坐标径向损失的叠加权重')
parser.add_argument('--sc_w', type=float, default=0.0,
                    help='星凸投影损失（可微形状约束）的叠加权重')
parser.add_argument('--ac_w', type=float, default=0.1,
                    help='actcont 周长/面积项的权重（初始约为主损失的 8%%）')
parser.add_argument('--otbl_cost', type=str, default='clamp', choices=['clamp', 'soft'],
                    help='otblv 代价形状：clamp=硬截断 min(d/τ,1)；soft=1−exp(−d/τ) 保序软截断')
parser.add_argument('--otbl_term', type=str, default='sym', choices=['sym', 'fp', 'fn', 'max'],
                    help='otblv 指派方向：sym=双向 Sinkhorn；fp=罚预测多余边界；'
                         'fn=罚 GT 漏配边界；max=两侧取最大（最贴 HD）')
parser.add_argument('--otbl_hd_w', type=float, default=0.2,
                    help='otblhd 的边界 top-k HD 项权重')
parser.add_argument('--otbl_hd_k', type=int, default=16,
                    help='otblhd 每侧取最远的边界点数')
parser.add_argument('--otbl_hd_tau', type=float, default=16.0,
                    help='otblhd 的 HD 距离截断（像素）')
parser.add_argument('--cahl_w', type=float, default=0.1,
                    help='cahl 的孤立岛惩罚权重')
parser.add_argument('--cahl_tau', type=float, default=8.0,
                    help='cahl 的孤立岛距离阈值（像素）')
parser.add_argument('--surfdice_w', type=float, default=0.5,
                    help='surfdice 的表面 Dice 权重')
parser.add_argument('--surfdice_tau', type=float, default=4.0,
                    help='surfdice 的容差带半径（像素）')
parser.add_argument('--rhd_alpha', type=float, default=150.0,
                    help='rhd_term=h 时 LogSumExp 的温度（论文默认 150）')
parser.add_argument('--rhd_profile', type=str, default='mean', choices=['mean', 'tail', 'topk'],
                    help='距离项的聚合方式（2026-11-28）：mean = 论文的算术均值（默认，逐位不变）；'
                         'tail = p 范数聚合，由最远的那批误差像素主导，值域 [0,1]（相对窗口半径），'
                         '配套 --rhd_w 需放大到 0.1~0.2 才与旧 0.5 份额相当；'
                         'topk（2026-11-30）= 漏检/错检两侧各取最远 k 个像素、分母固定为 k，'
                         '彻底去掉 1/N 稀释，排序键为纯精确距离且不封顶')
parser.add_argument('--rhd_topk', type=int, default=64,
                    help='--rhd_profile topk 每侧取的像素个数 k（分母也是 k）')
parser.add_argument('--rhd_topk_tau', type=float, default=0.5,
                    help='--rhd_profile topk 划分错检/漏检候选集的硬阈值')
parser.add_argument('--rhd_topk_scale', type=float, default=16.0,
                    help='--rhd_profile topk 的距离归一尺度（px）；SPARC 标注半宽约 19 px，'
                         '取 16 使损失量级为 O(1) 份额，配套 --rhd_w 建议 0.1~0.3')
parser.add_argument('--rhd_topk_shape', type=str, default='linear',
                    choices=['linear', 'sqrt', 'log', 'cap', 'unit'],
                    help='topk 入选后「距离→惩罚权重」的形状（排序始终用纯距离，两者解耦）：'
                         'linear = d/scale（默认）；sqrt/log = 次线性，压远端梯度；'
                         'cap = 距离封顶 --rhd_topk_cap；unit = 入选后等权（纯 OHEM，'
                         '用于把「选谁」与「罚多重」两个机制拆开归因）')
parser.add_argument('--rhd_topk_cap', type=float, default=32.0,
                    help='--rhd_topk_shape cap 的距离上限（px）')
parser.add_argument('--rhd_spacing_yx', type=float, default=1.0,
                    help='AADL（2026-12-02）：224 网格纵向/横向物理间距比 sy/sx，'
                         '只在 --rhd_profile topk 下生效；1.0 = 旧像素口径，'
                         '本数据诊断中位 0.665（原始像素正方形，resize 后纵向被压缩）')
parser.add_argument('--rhd_sched', type=str, default='const',
                    choices=['const', 'linear', 'cosine'],
                    help='rhd 项权重的时程（复用 boundary 的同一套曲线）：'
                         'const = 全程 --rhd_w（历史口径，逐位不变）；'
                         'linear/cosine = 从 --rhd_ramp_start 起、在 --rhd_ramp_frac '
                         '比例的 epoch 内由 --rhd_w0 升到 --rhd_w1')
parser.add_argument('--rhd_w0', type=float, default=0.0,
                    help='--rhd_sched 非 const 时的起始权重')
parser.add_argument('--rhd_w1', type=float, default=-1.0,
                    help='--rhd_sched 非 const 时的末端权重（-1 = 取 --rhd_w）')
parser.add_argument('--rhd_ramp_start', type=float, default=0.0,
                    help='权重开始上升的 epoch 比例，[0,1]')
parser.add_argument('--rhd_ramp_frac', type=float, default=0.7,
                    help='权重上升占用的 epoch 比例，(0,1]')
parser.add_argument('--rhd_p', type=float, default=4.0,
                    help='--rhd_profile tail 的 Lp 指数 p（1 = 退回均值，→∞ = 最大值）')
parser.add_argument('--poly_eps', type=float, default=0.0,
                    help='Poly-1 附加项权重 ε（Leng et al., ICLR 2022）：ε·(1−p_t)，默认 0 关闭')
parser.add_argument('--perim_w', type=float, default=0.0,
                    help='软周长匹配项权重（预测周长 vs 标注周长的相对平方误差），默认 0 关闭')
parser.add_argument('--edge_grad_w', type=float, default=0.0,
                    help='边缘梯度对齐项权重（1−|cos(∇p,∇I)|，按图像梯度幅值加权），默认 0 关闭')
parser.add_argument('--edge_grad_smooth', type=int, default=1,
                    help='边缘梯度对齐前对图像做 3×3 均值平滑的次数（0 = 不平滑，超声散斑下不建议）')
parser.add_argument('--rhd_base', type=str, default='ce_dice',
                    choices=['ce_dice', 'bce_dice_sum', 'bw_ce_dice'],
                    help='--loss rhd 的基础项口径：ce_dice = 历史 0.5CE+0.5Dice；'
                         'bce_dice_sum = A0 口径（BCE+Dice 各 1.0），用于「A0 基线 → +RHD」单变量对照；'
                         'bw_ce_dice = A0 基础项 + GT 边界带加权 CE（2026-12-01，配 --cbw_lambda/--cbw_radius）')
parser.add_argument('--rhd_gate', type=int, default=0,
                    help='门控加权区域 HD 项（2026-11-25）：只用 --loss rhd + --fgr 1 时可开；'
                         '权重 w = 1 + gamma·归一化(FGR 门控高频响应)，让距离项只在'
                         '「高频证据强且门信任」的位置追问边界误差，抑制在模糊/散斑区硬锐化')
parser.add_argument('--rhd_gate_gamma', type=float, default=1.0,
                    help='门控加权强度 gamma（0 = 退化回原 RHD）')
parser.add_argument('--mom_w', type=float, default=1.0,
                    help='mom 损失权重（2026-11-27）：形状矩项 = 0.5·面积 + 0.3·质心 + 0.2·二阶矩，'
                         '三项都是无量纲相对误差，初始量级约 0.05~0.2，故默认 1.0 与区域项同量级')
parser.add_argument('--bdice_w', type=float, default=0.5,
                    help='bdice 损失权重（2026-11-27）：容差带边界 Dice 的 1-dice 值初始约 0.3~0.5，'
                         '故 0.5 时与 1.0 量级的区域项同为百量级梯度')
parser.add_argument('--bdice_tau', type=int, default=2,
                    help='bdice 的容差半径（像素）：GT 轮廓内外各 tau 像素组成计分带；'
                         'tau=1 等价 3x3 内外环，tau=2 容忍标注抖动')
parser.add_argument('--bdou_w', type=float, default=0.5,
                    help='bdou 损失权重（2026-12-09）：B-DoU 值域 [0,1]，与 Dice 同量纲；'
                         '0.5 时与 A0 的 Dice 项（1.0）同数量级')
parser.add_argument('--bdou_alpha_floor', type=float, default=0.0,
                    help='bdou 自适应 α 的下界：α = max(min(1−2C/S, alpha_max), floor)；'
                         '细结构 2C/S>1 时被夹到 floor（默认 0）')
parser.add_argument('--bdou_alpha_max', type=float, default=0.8,
                    help='bdou 自适应 α 的上截断（官方实现 min(α,0.8)，默认 0.8；'
                         '原文 Eq.3 为 1−2C/S，官方额外截断到 0.8）')
parser.add_argument('--skelrecall_w', type=float, default=0.5,
                    help='skelrecall 损失权重（2026-12-09）：Skeleton Recall 值域约 [-1,0]；'
                         '0.5 与 A0 的 Dice 项（1.0）同数量级')
parser.add_argument('--skelrecall_tube', type=int, default=2,
                    help='skelrecall 管道骨架膨胀半径（官方默认 2，菱形核）')
parser.add_argument('--fdfunet_variant', type=str, default='full', choices=['full', 'unetstar'],
                    help='full = 完整 FDFUNet（DRDAC + MFDF + ASCA）；unetstar = 论文同构基线 UNet*')
parser.add_argument('--fdfunet_ablate', type=str, default='',
                    choices=['', 'no_drdac', 'no_mfdf', 'no_asca'],
                    help='FDFUNet 单模块减法消融（只在完整版上关一个模块）：'
                         'no_drdac = 编码器 DRDAC 换普通 3×3 卷积；'
                         'no_mfdf = FEM 只留 ASCA；no_asca = FEM 只留 MFDF')
parser.add_argument('--wmren_ablate', type=str, default='',
                    choices=['', 'unet_enc', 'unet_dec',
                             'no_wave', 'no_mlkm', 'no_rem', 'no_gate'],
                    help='WMREN 模块归因的原位替换：unet_enc = 四个 WRMM 换 U-Net 编码块；'
                         'unet_dec = 三级 REM 换 U-Net 的 cat+DBB 融合；'
                         'no_wave = WRDM 只留残差支；'
                         'no_gate = 去掉 Eq.(4)(5) 的 softmax 软加权；'
                         'no_mlkm = WRMM 去掉多尺度大核；no_rem = REM 退化为 Concat+1×1')
parser.add_argument('--wmren_wave_op', type=str, default='haar', choices=['haar', 'lapf'],
                    help='WMREN 的 WRDM 高频分解算子：haar（默认）/ lapf（全分辨率拉普拉斯幅值）')
parser.add_argument('--wmren_no_wave', type=int, default=0,
                    help='1 = WRDM 去掉左支小波（只留残差支）；可与 --wmren_ablate unet_dec 叠加，'
                         '用于在 K2 宿主上做「小波支整体值多少」控制臂')
parser.add_argument('--wmren_no_gate', type=int, default=0,
                    help='1 = WRDM 去掉 Eq.(4)(5) 的 softmax 软加权（固定 0.5）；同样可与 unet_dec 叠加')
parser.add_argument('--wmren_no_mlkm', type=int, default=0,
                    help='1 = WRMM 去掉 MLKM 多尺度大核单元（WRDM 输出直接 1×1 回通道）；同样可与 unet_dec 叠加')
parser.add_argument('--wmren_enc', type=str, default='wrmm', choices=['wrmm', 'r50', 'r50deep', 'r50wrmm', 'r50seq'],
                    help="WMREN 的编码器：wrmm（默认，stem+4×WRMM，从零训）/ "
                         "r50（R50 conv_root+block1~3 整体替换编码器、WRMM 全不建，"
                         "用于问「换成 R50 编码器值多少」，不是「WMREN 的预训练版」）/ "
                         "r50deep（只把后两级 WRMM 原位换成 R50 block2/block3，"
                         "输入输出逐级同形：56²/256→28²/512、28²/512→14²/1024，"
                         "浅两级 WRMM 与小波支全保留）/ "
                         "r50wrmm（R50 全段不截断，conv_root+block1~3 的 3/4/6 出四级特征，"
                         "再逐级接 WRMM 的 stride=1 同级精炼，形状不变；"
                         "即「强骨干提特征 + 自己的编码器吃这些特征」）/ "
                         "r50seq（R50 与 WRMM 串行：WRMM1 的 112² 输出既作 skip 又喂 block1，"
                         "WRMM2/3/4 的输出同理既作 skip 又喂下一级 block，"
                         "WRMM 特征真正进入编码器主链）")
parser.add_argument('--wmren_dec_wrmm', type=int, default=0, choices=[0, 1, 2, 3],
                    help='解码器 WRMM（2026-11-20，把编码器的 WRMM 镜像搬到解码器，'
                         'WRDM 走 stride=1 同级精炼，挂在每个解码级融合块输出之后；'
                         '高频分解算子沿用 --wmren_wave_op）：'
                         '0 = 不挂；1 = 四级全挂（28²/512、56²/256、112²/128、224²/64）；'
                         '2 = 只挂浅两级（112²/128、224²/64）；3 = 只挂 224²/64。'
                         '可与 --wmren_enc r50 叠加（R50 占编码器、WRMM 占解码器，'
                         '这就是「ResNet + U-Net 解码器 + 解码器小波」那台宿主）')
parser.add_argument('--ddbe_hf_op', type=str, default='haar', choices=['haar', 'none', 'plain', 'lapf'],
                    help='DDBE 高频支算子：haar（默认）/ '
                         'none（HF 支置零，作为「频域支整体值多少」对照）/ '
                         'plain（ddbectl 去分解对照臂 2026-11-09：三支全吃同一普通特征，'
                         '参数量与 haar/lap 逐位一致，归因「拼接改写 vs 频率内容」）/ '
                         'lapf（2026-11-24：全分辨率拉普拉斯卷积，不分解、不转置卷积上采样；必须配 --ddbe_nolf 1）')
parser.add_argument('--r50_fdf', type=str, default='none', choices=['none', 'drdac', 'drdac_mfdf', 'full'],
                    help='FDFUNet 模块渐进上 R50（2026-11-09 规划，验证 A.7 减法消融'
                         '排除不掉的组合协同）：drdac = 编码器四级 + DRDAC（恒等起步）；'
                         'drdac_mfdf = +编码/解码各四级 FEM（MFDF only）；'
                         'full = FEM 开 ASCA（完整模块组）。全部外加不替换')
parser.add_argument('--fgr', type=int, default=0,
                    help='1 = 挂 FGR（拉普拉斯频带 + FcaNet 式 DCT 谱门 + 1×1 改写，'
                         'fuse 零初始化恒等起步；位置由 --fgr_pos 决定，默认解码器四级；'
                         '「只有频带内容 + 轻门控」，与 ddbectl/plain 构成双向归因对照）')
parser.add_argument('--fgr_mode', choices=['whole', 'band'], default='whole',
                    help='--fgr 1 时的改写核档位：whole = 单枚 2C→C 核搅两带（原 FGR）；'
                         'band = 高低频各一枚 C→C 零核并联（FBGR 分带档，R50 上解决'
                         'FGR 与 DDBE 同点串联互覆的算子同型问题）')
parser.add_argument('--fgr_pos', choices=['dec', 'enc', 'skip'], default='dec',
                    help='--fgr 1 时的挂载位置（2026-11-13 位置研究）：dec = 解码器'
                         '四级输出（历史位置）；enc = 编码器主干四级输出（改写后继续'
                         '下采样并作 skip）；skip = 只改写送进解码器的 skip 副本。'
                         'enc/skip 目前只接 --arch unet')
parser.add_argument('--fgr_cross', type=int, default=0,
                    help='1 = FGR-Cross：hf 支取本级 skip 的全分辨率 Laplacian 幅值，'
                         'DCT 谱门 + 零初始化 fuse 照旧；只接 --fgr 1 --fgr_pos dec，改写仍落在主链上')
parser.add_argument('--fgr_cross_diff', type=int, default=0,
                    help='已废弃：split 档删除后 lapf 不再搬运低频/做差分，>0 会直接报错')
parser.add_argument('--fgr_band', choices=['lapf', 'split'], default='lapf',
                    help='频带支算子（2026-12-01）：只剩 lapf = 全分辨率 Laplacian 直通，'
                         '不拆子带、不留低频；旧 split 档已删除')
parser.add_argument('--fgr_v3', type=int, default=0,
                    help='1 = FGR-Cross v3（2026-11-30）：替代式三源门控融合'
                         '（w 通道门 × m 对齐空间门，[x, hf_skip, lf_ctx] 动态加权后 concat + 1×1；'
                         '默认直接替代、正常初始化；--fgr_residual 1 回退残差零核对照档）。'
                         '只接 --arch unet --fgr 1 --fgr_pos dec，与 --fgr_cross 互斥')
parser.add_argument('--fgr_ctx', choices=['single', 'agg'], default='single',
                    help='--fgr_v3 1 时 ctx 来源：single = 只用更深一级编码特征；'
                         'agg = 自顶向下级联聚合全部更深层（每级多一枚 C/2→C 横向 1×1）')
parser.add_argument('--fgr_gate_m', type=int, default=1,
                    help='--fgr_v3 1 时的对齐空间门 m：1 = 开（W_s/W_x 投影后逐位置点积）；'
                         '0 = 关（只剩通道谱门 w，消融臂）')
parser.add_argument('--fgr_residual', type=int, default=0,
                    help='--fgr_v3 1 时：0 = 直接替代（默认）；1 = 残差零核版（恒等起步对照臂）')
parser.add_argument('--fgr_ddbe_couple', type=int, default=0,
                    help='1 = 编码器 FGR 与解码器 DDBE 跨位置耦合：把编码器四级 FGR 的'
                         '逐通道谱门按分辨率投递到解码器同级 DDBE 的 HF/LF 两支'
                         '（零参数接口，参数量与「编码器 FGR + 解码器 DDBE 各挂其位」'
                         '的组合臂逐位一致）。需要 --arch unet + --ddbe 4 + '
                         '--fgr 1 --fgr_pos enc 同时给')
parser.add_argument('--unc_gate', type=int, default=0,
                    help='1 = 不确定性门控特征细化（CCFR UncertaintyGate 单变量移植）：'
                         '解码器末级特征按 g=clamp((1-ew)·4p(1-p)+ew·E, min) 混合'
                         '局部/全局统计，残差零初始化恒等起步；只接 --arch baseline '
                         '--vit_layers 0，与 sdf/ds/abl/hr_head/bdfr_v2 互斥')
parser.add_argument('--unc_gate_ew', type=float, default=0.5,
                    help='--unc_gate 1 时边缘强度 E 的权重（其余为预测不确定性 4p(1-p)；'
                         '默认 0.5/0.5，同 CCFR Eq.5）')
parser.add_argument('--unc_gate_mfloor', type=float, default=0.1,
                    help='--unc_gate 1 时门下限（默认 0.1，同 CCFR）')
parser.add_argument('--raf', type=int, default=0,
                    help='1 = 区域权重特征融合（2026-12-11 用户提供结构图）：解码器 '
                         '112²/56²/28² 三级特征 1×1 统一通道 → 池化到公共网格 → 三支逐像素 '
                         'softmax 区域权重 ⊙ 编码器 224² 特征 → 3×3 区域特征 → α 加权求和 → '
                         '零初始化残差回写末级解码特征。只接 --arch unet --unet_style plain，'
                         '与其它改写/融合臂互斥（单变量臂）')
parser.add_argument('--raf_c', type=int, default=32,
                    help='--raf 1 时区域特征的公共通道数（默认 32，与 U-Net base32 的末级同宽）')
parser.add_argument('--raf_pool', type=int, default=28,
                    help='--raf 1 时 softmax 区域权重的公共网格边长（默认 28，与解码器最深层一致）')
parser.add_argument('--freeze', type=str, default='none',
                    choices=['none', 'fgr', 'fgr_head', 'fgr_dec', 'fgr_enc', 'dec'],
                    help='冻结档（2026-11-29，训练阶段协议）：决定哪些参数承担梯度。'
                         'fgr = 只训改写器；fgr_head = 改写器 + 分割头；'
                         'fgr_dec = 改写器 + 整个解码器 + 头（含 FGR 所在主链）；'
                         'fgr_enc = 改写器 + 编码器；dec = 只调解码器 + 头（省掉改写的对照）。'
                         '冻结的子模块同时切 eval，BN running stats 不再更新')
parser.add_argument('--freeze_lr', type=float, default=1e-3,
                    help='冻结档下可训练参数的学习率（默认 1e-3；只训小模块时才用得上）')
parser.add_argument('--init_ckpt', type=str, default='',
                    help='阶段一权重路径（.pth）：在 load_from 之后载入，只允许改写器'
                         '那几层是 missing（其余必须完全对上），用于 ROST 两阶段训练')
parser.add_argument('--eff', type=int, default=0,
                    help='1 = 编码器跨尺度频率融合 EFF（自顶向下级联：hf(x_i) + '
                         'lf(深层上下文)，通道轴频率门控改写，fuse 零初始化恒等起步；'
                         '只接 --arch unet，与 --fgr/--ddbe 等单变量互斥）')
parser.add_argument('--eff_mode', default='whole', choices=['whole', 'band'],
                    help='EFF 改写核：whole = 单核 2C→C（首版）；band = hf/lf 各一枚 '
                         'C→C 零核并联（EFF-v2，修串带；+C bias/级）')
parser.add_argument('--eff_lfdiff', type=int, default=0,
                    help='1 = EFF 的 lf 改成 LL(ctx)−LL(x)（跨尺度低频增量，剔掉与自身'
                         '低频共线的部分；EFF-v2 的另一条改动，无新增参数）')
# ---- 编码器分带重投影（2026-11-18）：位置消融（浅 1,2 / 深 3,4 / 四级 / 跨级门）----
parser.add_argument('--brp', type=int, default=0,
                    help='1 = R50 编码器挂分带重投影 BRP（hf/lf/上下文三支拼接 → 1×1 '
                         '重投影 → 零初始化残差，4C²+28C/级）；形态取自解码器上唯一有 '
                         'R50 正证据的 DDBE（+0.435/+0.506），用来分辨「位置否掉」还是「门控'
                         '回注形态否掉」。只接 --arch baseline --vit_layers 0，单变量互斥')
parser.add_argument('--brp_levels', default='1,2',
                    help='BRP 挂载级号（1-based，逗号分隔）：1=112²/64（stem）、'
                         '2=55²/256（block1，padding hack 前）、3=28²/512、4=14²/1024。'
                         '浅层=1,2（默认，+288k 参数）；深层=3,4（+5.29M）；四级=1,2,3,4')
parser.add_argument('--brp_gate', type=int, default=0,
                    help='1 = 浅级门→深级门单向传递：浅级 sigmoid(α·mean_c(hf)) 空间门缩放到'
                         '深级分辨率，只作用于频带支（只传门不传内容，规避 EFF 跨尺度低频'
                         '共线的 −1.14 失败模式）。需要至少两级')
parser.add_argument('--brp_control', type=int, default=0,
                    help='1 = 等参数量随机频带对照：hf/lf 换成同形状固定随机缓冲（零参数），'
                         '回答「涨的是频率内容还是多出来的 4C² 容量」')
# ---- FreqDINO（arXiv 2512.11335）移植批：MFEA / FGBR 四级全挂解码器输出 ----
parser.add_argument('--fd_mfea', type=int, default=0,
                    help='1 = 解码器四级（28²/256→224²/16）全挂 MFEA：两级 Haar 分解 + '
                         '边界/结构通道注意力改写，λ=0.3、α=β=0.5，γ 零初始化恒等起步')
parser.add_argument('--fd_fgbr', type=int, default=0,
                    help='1 = 同四级全挂 FGBR：两级高频逐级降维出 8×min(64,C) 维边界原型，'
                         'Q 来自空间特征、K/V 来自原型（8 头×min(128,C) 维，ω=0.2），'
                         'W_O 零初始化恒等起步')
parser.add_argument('--cbam', type=int, default=0, choices=[0, 1, 2],
                    help='DDBE 的 CBAM 归因对照，只留 1×1（零初始化）+ CBAM 残差，'
                         '不建 HF/LF/CTX 频带支。1 = 标准 DecoderCup 四级输出；'
                         '2 = BDFR 解码器、与 lapf DDBE 同级同位（须配 --bdfr_v2 1 --bdfr_ddbe 0）。'
                         '用来回答「DDBE 的增益是否只来自融合后的 CBAM」；均与其它改写/融合臂互斥')
# ---- 低分样本诊断后的补管道支路 ----
parser.add_argument('--head_hr', type=int, default=0,
                    help='1 = 解码器 224² 级接原图全分辨率证据支路（I / 5×5 均值 / 21×21 均值 / '
                         '9×9 局部标准差 4 通道 → 两层 3×3 → logits 残差，末层零初始化恒等起步）')
parser.add_argument('--main_bl_w', type=float, default=0.0,
                    help='主分割头额外加 Kervadec 边界损失（距离图加权）的权重，0 = 关闭。'
                         '按初始量级标定，建议 1.0~5.0')
parser.add_argument('--dec_wrmm', type=int, default=0, choices=[0, 1, 2, 3],
                    help='解码器 WRMM（2026-11-20）：把 unet_wmren 编码器的 WRDM 镜像搬到解码器，'
                         'stride=1 同级精炼，挂在每级 DBB 之后（U-Net：28²/512→224²/64；'
                         'DecoderCup：28²/256→224²/16）。0 = 不挂；1 = 四级全挂；'
                         '2 = 只挂浅两级（112²、224²）；3 = 只挂 224²。'
                         '支持 --arch unet 与 --arch baseline（vitL0 = R50+DecoderCup）。')
parser.add_argument('--dec_wrmm_op', type=str, default='haar', choices=['haar', 'lapf'],
                    help='解码器 WRDM 的频带算子：haar 默认 / '
                         'lapf = 全分辨率拉普拉斯幅值（不分解、不降采样、不插值回填，2026-11-24 新增）；'
                         '只在 --dec_wrmm 打开时生效')
parser.add_argument('--dec_wrmm_mlkm', type=int, default=0,
                    help='1 = 解码器挂完整 WRMM（WRDM → MLKM），0 = 只挂 WRDM（2026-11-20 起的历史口径）。'
                         '算子沿用 --dec_wrmm_op，档位沿用 --dec_wrmm')
parser.add_argument('--dec_wrmm_nolf', type=int, default=0,
                    help='1 = 解码器 WRDM 丢掉低频 LL，只喂三个高频细节槽（3C）进 1×1，'
                         '即「高频细节支 + 残差卷积支」两分支臂（2026-11-21 新增，单变量）。'
                         '必须与 --dec_wrmm 同开；可与 --dec_wrmm_mlkm 叠加成「高频 + MLKM」')
parser.add_argument('--sdf', type=str, default='none', choices=['none', 'aux', 'out'],
                    help='连续界面表示（距离场）：out = 分割输出改成带符号距离场，掩膜由零水平集'
                         '给出（无 argmax 整像素量化）；aux = 保留分类头作输出，距离场只作窄带'
                         '辅助监督；none = 关闭。目标由 GT 逐样本距离变换生成，与数据集统计无关。'
                         '仅 --arch baseline（TransUNet）支持。')
parser.add_argument('--sdf_w', type=float, default=1.0,
                    help='距离场损失权重（L1 已按 tau 归一化，1.0 即与 CE/Dice 同量级）')
parser.add_argument('--sdf_tau', type=float, default=12.0,
                    help='距离场饱和半径（像素）：只在该窄带内监督，也决定输出的取值范围')
# ---- 损失设计 v2：三个换角度的项（几何场 / 扰动一致性 / 多尺度深监督）----
parser.add_argument('--ds', type=int, default=0,
                    help='多尺度深监督：解码 56²/112² 两级各挂一个 1×1 分类头，损失权重 0.15/0.3'
                         '（浅层更大），推理只取主输出、零推理开销。支持 --arch baseline（标准'
                         ' DecoderCup，不含 --bdfr_v2）与 --arch unet。')
parser.add_argument('--abl', type=int, default=0,
                    help='Active Boundary Loss（AAAI 2022）：训练时在解码器 224² 输出上挂 8 方向'
                         '头，只在当前预测边界像素上监督"往 GT 边界移动一步"的方向。'
                         '只接 --arch baseline（标准 DecoderCup），推理不参与。')
parser.add_argument('--abl_w', type=float, default=0.2,
                    help='ABL 方向项权重（方向 CE 初始约 ln8≈2.08，0.2 即主损失的 ~9%%）')
parser.add_argument('--abl_warmup', type=int, default=10,
                    help='ABL 线性预热轮数：前 N 轮权重从 0 升到 --abl_w（预测边界早期不可靠）')
parser.add_argument('--abl_thr', type=float, default=0.1,
                    help='预测边界判据：4 邻域 max KL 超过该阈值才计入方向监督')
parser.add_argument('--cons_w', type=float, default=0.0,
                    help='斑点扰动一致性权重（0 = 关闭）：同一图像两种斑点实现下前景预测的'
                         ' 1−Dice；第二视角同时各自照旧算 0.5CE+0.5Dice。前 --cons_warmup 轮'
                         '从 0 线性升到该值。')
parser.add_argument('--cons_sigma', type=float, default=0.08,
                    help='乘性斑点扰动强度：x·(1+n)，n~N(0,σ²)，默认 0.08（模拟超声乘性斑点，'
                         '不是逐像素白噪声）')
parser.add_argument('--cons_gain', type=float, default=0.1,
                    help='每样本整体增益扰动幅度：乘性标量 ~U(1−g, 1+g)，模拟增益/TGC 变化；0 = 关')
parser.add_argument('--cons_warmup', type=int, default=20,
                    help='一致性项与第二视角损失的线性预热轮数')
parser.add_argument('--cons_off', type=int, default=0,
                    help='1 = 控制臂：第二视角用同一张图（不扰动），一致性恒为 0，只剩双前向/BN'
                         '统计的效应，用于排除"多跑一次前向"带来的假增益')
# ---- 训练侧 NaN/Inf 守卫 ----
parser.add_argument('--nan_patience', type=int, default=20,
                    help='单步损失非有限时跳过该步；连续这么多次仍非有限就中止训练（'
                         '防止 NaN 权重落盘后仍被队列当成功收口），默认 20')
# ---- CCFR（ESWA-D-25-34301）两阶段训练 ----
parser.add_argument('--ccfr_stage', type=str, default='both', choices=['both', '1', '2'],
                    help='both = 先训 EA-Net 再训 flow；1 = 只训 EA-Net；2 = 只训 flow（须给 --ccfr_stage1_ckpt）')
parser.add_argument('--ccfr_stage1_ckpt', type=str, default='',
                    help='--ccfr_stage 2 时加载的 EA-Net 权重')
parser.add_argument('--stage1_epochs', type=int, default=100, help='EA-Net 训练轮数（论文 100 ep）')
parser.add_argument('--stage1_pick', type=str, default='best',
                    help="stage2 用哪一轮 EA-Net：'best' = 按 val Dice 选最优（论文 best-performing），"
                         "或写整数轮次")
parser.add_argument('--stage1_val_ratio', type=float, default=0.1,
                    help='Stage-1 选模用的 val 比例（按病例从 train 切，0 = 关掉、退回 test 曲线）')
parser.add_argument('--stage1_lr', type=float, default=1e-3)
parser.add_argument('--stage1_wd', type=float, default=0.01)
parser.add_argument('--edge_w', type=float, default=0.4, help='边缘监督权重（论文 0.4）')
parser.add_argument('--edge_kernel', type=int, default=3,
                    help='由 GT 掩膜提边缘标签的形态学核尺寸（论文未给算子，固定 3 = 1 像素环带）')
parser.add_argument('--stage2_epochs', type=int, default=20)
parser.add_argument('--stage2_lr', type=float, default=1e-4)
parser.add_argument('--stage2_wd', type=float, default=0.01)
parser.add_argument('--flow_steps', type=int, default=5, help='推理 Euler 步数 K（论文 K=5）')
parser.add_argument('--flow_alpha', type=float, default=1.0, help='速度目标缩放 α（论文 α=1）')
parser.add_argument('--w_vel', type=float, default=5.0, help='速度损失权重（论文 5:1:5）')
parser.add_argument('--w_bce', type=float, default=1.0)
parser.add_argument('--w_dice', type=float, default=5.0)
parser.add_argument('--ccfr_base', type=int, default=56, help='EA-Net 基础通道（56 → 24.4M，对齐论文 U-Net 量级）')
parser.add_argument('--flow_base', type=int, default=32, help='flow 头基础通道')
parser.add_argument('--ccfr_mfloor', type=float, default=0.1, help='不确定性门 M 下限')
parser.add_argument('--ccfr_medgew', type=float, default=0.5, help='M 中边缘强度权重（其余为 Pc(1-Pc)）')
parser.add_argument('--ccfr_nocond', type=int, default=0, help='1 = 去掉结构条件注入（w/o condition 消融）')
parser.add_argument('--ccfr_nounc', type=int, default=0, help='1 = 去掉不确定性门（w/o uncertainty 消融）')
parser.add_argument('--ccfr_noattn', type=int, default=0,
                    help='1 = Stage 1 去掉每级空间注意力（=U-Net 底座），边缘支与其余超参不动')
parser.add_argument('--ccfr_pretrain', type=int, default=0,
                    help='1 = EA-Net 编码器换成 ImageNet21k 预训练 R50（灰度复制 3 通道输入），'
                         '对齐论文；0 = 从零 1 通道纯卷积 U-Net（统一口径版本）。'
                         '1 时 --ccfr_base 无效（先验通道由 R50 固定为 64/256/512/1024）')
parser.add_argument('--stage1_lr_enc', type=float, default=1e-4,
                    help='--ccfr_pretrain 1 时预训练编码器的 lr（解码器/边缘支仍用 --stage1_lr）')
args = parser.parse_args()

# 2026-11-21 A0 配方总开关：一条 --recipe a0 统一点亮同组研究生 A0 的训练口径
# （AdamW 1e-4 + wd 0.01 + cosine→1e-6 + clip 1.0 + BCE/Dice 各 1.0 + 100 ep + A0 数据链）。
# 显式命令行项优先：--recipe 只做缺省填充，已在命令行里给过的保持原值。
if getattr(args, 'recipe', '') == 'a0':
    given = {a.split('=')[0].lstrip('-').replace('-', '_') for a in sys.argv[1:] if a.startswith('--')}
    defaults = [
        ('optim', 'adamw'), ('base_lr', 1e-4), ('wd', 0.01), ('sched', 'cosine'),
        ('min_lr', 1e-6), ('clip_grad', 1.0), ('loss', 'bce_dice_sum'), ('max_epochs', 100),
        ('a0_prep', 1), ('align_proto', 0), ('select_val', 1),
    ]
    for name, value in defaults:
        if name not in given:
            setattr(args, name, value)
    print('[recipe] a0 生效：optim=%s lr=%g wd=%g sched=%s min_lr=%g clip=%g loss=%s ep=%d prep=%s'
          % (args.optim, args.base_lr, args.wd, args.sched, args.min_lr, args.clip_grad,
             args.loss, args.max_epochs,
             'a0' if args.a0_prep else ('compare' if args.align_proto else 'legacy')))

# 完整 TransUNet（含 ViT 段）硬封存（CLAUDE.md 第 18 条，2026-11-17 口径修订）：
# --arch baseline --vit_layers 0 = R50 + DecoderCup，是现行默认 ResNet50 宿主，放行；
# --vit_layers>=1（默认 12）才是被封存的完整 TransUNet，不带 --arch 的老命令行仍会被拦下。
if args.arch == 'baseline' and args.vit_layers > 0 and not args.allow_legacy_tu:
    parser.error(
        '--arch baseline 且 --vit_layers>=1 是完整 TransUNet 线（R50-ViT-B_16 + DecoderCup），已封存，禁止新训练。\n'
        '  默认骨干请用：\n'
        '    ResNet50 = --arch baseline --vit_layers 0   （R50 + DecoderCup，90.4903 那一行的宿主）\n'
        '    U-Net    = --arch unet\n'
        '  确需复现历史 TransUNet 读数时才显式加 --allow_legacy_tu 1（见 CLAUDE.md 第 18/20 条）。')

if args.ddbe and args.arch not in ('baseline', 'unet'):
    parser.error('--ddbe 只接了 baseline/unet 解码器（dual 的融合在编码器接点，未接 DDBE）')
if not 0 <= args.ddbe <= 4:
    parser.error('--ddbe 取值 0~4')
if args.r50_fdf != 'none':
    if args.arch != 'baseline':
        parser.error('--r50_fdf 只接了 baseline（R50 编码器 + TransUNet 解码器）')
    if args.ddbe or args.bdfr_v2 or args.ffusion:
        parser.error('--r50_fdf 与 --ddbe/--bdfr_v2/--ffusion 互斥'
                     '（A.7 组合协同单独成臂，不与已有模块纠缠）')
if args.fgr:
    if args.arch not in ('baseline', 'unet'):
        parser.error('--fgr 只接了 baseline/unet（解码器四级输出改写；unet 可用 --fgr_pos）')
    if args.arch == 'baseline' and (args.bdfr_v2 or args.ffusion):
        parser.error('--fgr 与 --bdfr_v2/--ffusion 互斥（同为解码器改写面；'
                     '--ddbe 允许组合 = FGR+DDBE 双模块臂，同点串联 ddbe→fgr）')
if args.fgr_mode != 'whole' and not args.fgr:
    parser.error('--fgr_mode 只在 --fgr 1 时有效（没有 FGR 就没有档位）')
if args.fgr_pos != 'dec':
    if not args.fgr:
        parser.error('--fgr_pos 只在 --fgr 1 时有效（没有 FGR 就没有位置）')
    if args.arch == 'baseline' and args.fgr_pos == 'skip':
        parser.error('--fgr_pos skip 只接了 unet（baseline 的 skip 在编码器内，用 enc）')
if args.fgr_cross_diff:
    parser.error('--fgr_cross_diff 已废弃（split 档删除；lapf 下不做低频差分）')
if args.fgr_cross:
    if not args.fgr:
        parser.error('--fgr_cross 需要 --fgr 1')
    if args.fgr_pos != 'dec':
        parser.error('--fgr_cross 只接 --fgr_pos dec（改写必须落在主链上，skip 副本位置已判负）')
    if args.fgr_ddbe_couple:
        parser.error('--fgr_cross 与 --fgr_ddbe_couple 互斥（后者要求编码器位置）')
if args.fgr_v3:
    if not args.fgr:
        parser.error('--fgr_v3 需要 --fgr 1')
    if args.fgr_pos != 'dec':
        parser.error('--fgr_v3 只接 --fgr_pos dec（替代必须落在主链上）')
    if args.fgr_cross:
        parser.error('--fgr_v3 与 --fgr_cross 互斥（v1/v3 不混挂）')
    if args.arch not in ('unet', 'baseline'):
        parser.error('--fgr_v3 只接 --arch unet / baseline（R50+DecoderCup）')
if args.fgr_ddbe_couple:
    # 跨位置耦合只有一个合法组合：编码器 FGR 供门、解码器 DDBE 四级吃门
    if args.arch != 'unet':
        parser.error('--fgr_ddbe_couple 只接了 --arch unet（编码器与解码器通道逐级配对）')
    if not (args.fgr and args.fgr_pos == 'enc'):
        parser.error('--fgr_ddbe_couple 需要 --fgr 1 --fgr_pos enc（门来自编码器 FGR）')
    if args.ddbe != 4:
        parser.error('--fgr_ddbe_couple 需要 --ddbe 4（解码器四级 DDBE 全挂）')
if args.unc_gate:
    # 门挂在宿主的「末级解码特征 → 分割头」之间：R50+DecoderCup 与标准 U-Net 两条路都接了；
    # sdf/ds/abl/hr_head 都会改变「分割头 → 概率 → 门」的读数口径，单变量臂不予混挂。
    if args.arch == 'baseline':
        if args.vit_layers != 0:
            parser.error('--unc_gate 在 baseline 上只接 --vit_layers 0（R50 + DecoderCup）')
    elif args.arch == 'unet':
        if args.unet_style != 'plain':
            parser.error('--unc_gate 在 unet 上只接 --unet_style plain（标准 U-Net 宿主）')
    else:
        parser.error('--unc_gate 只接 --arch baseline --vit_layers 0 或 --arch unet --unet_style plain')
    if args.sdf != 'none' or args.ds or args.abl or args.head_hr or args.bdfr_v2:
        parser.error('--unc_gate 与 sdf/ds/abl/hr_head/bdfr_v2 互斥'
                     '（门需要标准解码器末级 + 单一分割头，否则读数不可归因）')
    if args.unc_gate_ew < 0 or args.unc_gate_ew > 1:
        parser.error('--unc_gate_ew 取值 0~1')
    if args.unc_gate_mfloor < 0 or args.unc_gate_mfloor > 1:
        parser.error('--unc_gate_mfloor 取值 0~1')
if args.raf:
    # 挂在「解码器末端 → 分割头」之间：两个默认宿主都接（标准 U-Net 与 R50+DecoderCup），
    # 允许与 FCCF 的 --fgr 组合（用户 2026-12-11 指定的验证臂）；其余改写/融合仍互斥。
    on_unet = (args.arch == 'unet' and args.unet_style == 'plain')
    on_r50 = (args.arch == 'baseline' and args.vit_layers == 0)
    if not (on_unet or on_r50):
        parser.error('--raf 只接 --arch unet --unet_style plain 或 '
                     '--arch baseline --vit_layers 0（R50 + DecoderCup）')
    if (args.ddbe or args.sdf != 'none' or args.ds or args.asr
            or args.abl or args.bdfr_v2 or args.ffusion or args.dec_wrmm
            or args.unc_gate or args.eff or args.head_hr
            or args.fd_mfea or args.fd_fgbr or args.cbam):
        parser.error('--raf 与其它特征改写/融合臂互斥（--ddbe/--sdf/--ds/--asr/'
                     '--abl/--bdfr_v2/--ffusion/--dec_wrmm/--unc_gate/--eff/--head_hr/'
                     '--fd_mfea/--fd_fgbr/--cbam）；可与 --fgr（FCCF）叠加')
    if int(args.raf_c) <= 0 or int(args.raf_c) > 512:
        parser.error('--raf_c 取值 1~512')
    if int(args.raf_pool) <= 0:
        parser.error('--raf_pool 必须为正整数')
else:
    if args.raf_c != 32 or args.raf_pool != 28:
        parser.error('--raf_c/--raf_pool 只在 --raf 1 时有效（没有融合就没有公共网格）')
if args.enc_conv != 'std' or args.dec_conv != 'std':
    # DMA 卷积替换只接标准 U-Net 宿主；可与 FCCF（--fgr）叠加，但不得与其它
    # 卷积级改写同时开（否则增益无法归因到 DMA）。
    if not (args.arch == 'unet' and args.unet_style == 'plain'):
        parser.error('--enc_conv/--dec_conv 只接 --arch unet --unet_style plain')
    if args.asr:
        parser.error('--enc_conv/--dec_conv 与 --asr 互斥（同为卷积级改写）')
if args.freeze != 'none':
    # 冻结档只对「主链上的解码器改写」有定义：enc/skip 位置的改写没有独立的
    # 解码器分组，档位名会指错东西，直接拒绝
    if not (args.fgr and args.fgr_pos == 'dec'):
        parser.error('--freeze 需要 --fgr 1 --fgr_pos dec（先有主链改写器才谈得上冻结档）')
    if args.arch not in ('unet', 'baseline'):
        parser.error('--freeze 只接了 unet / baseline 两个宿主（前缀表只登记了这两个）')
    if not args.init_ckpt:
        # 不载阶段一权重就等于「冻结的编码器/解码器全是随机初始化」，跑出来没有意义
        parser.error('--freeze 必须给 --init_ckpt（阶段一权重），否则冻的是随机初始化')
if args.eff:
    if args.arch != 'unet':
        parser.error('--eff 只接了 unet（编码器跨尺度融合）')
    if (args.fgr or args.ddbe or args.asr or args.bdfr_v2
            or args.ffusion):
        parser.error('--eff 与 --fgr/--ddbe/--asr/--bdfr_v2/--ffusion 互斥'
                     '（位置/融合研究单变量臂）')
else:
    if args.eff_mode != 'whole' or args.eff_lfdiff:
        parser.error('--eff_mode/--eff_lfdiff 只在 --eff 1 时有效（没有 EFF 就没有改写核）')
if args.brp:
    # --brp 只接 R50 编码器（模块挂在 hybrid_model 上，见 ResNetV2.forward）；
    # 完整 TransUNet 已封存（CLAUDE.md §18），unet 的编码器是另一套积木（--fgr_pos enc 那批）
    if args.arch != 'baseline':
        parser.error('--brp 只接了 R50 编码器（--arch baseline --vit_layers 0）；'
                     'unet 上的编码器改写请用 --fgr/--eff')
    if args.vit_layers != 0:
        parser.error('--brp 只接 R50 + DecoderCup，必须同时给 --vit_layers 0'
                     '（完整 TransUNet 已封存）')
    lv = [v for v in str(args.brp_levels).replace(' ', '').split(',') if v != '']
    if not lv:
        parser.error('--brp_levels 不能为空（取 1/2/3/4 的子集：浅层 1,2，深层 3,4）')
    for v in lv:
        if v not in ('1', '2', '3', '4'):
            parser.error('--brp_levels 越界：%s（只允许 1/2/3/4，对应 112²/64、56²/256、'
                         '28²/512、14²/1024）' % v)
    if len(set(lv)) != len(lv):
        parser.error('--brp_levels 有重复级号（每一级只能挂一次）')
    if args.brp_gate and len(lv) < 2:
        parser.error('--brp_gate 需要至少两级（跨级门是浅级→深级，单级没有下游消费者）')
    # 单变量臂：与其它特征改写/融合面互斥（R50 上这些模块全部判负，混跑无法归因）
    if (args.fgr or args.ddbe or args.bdfr_v2 or args.ffusion
            or args.r50_fdf != 'none' or args.fd_mfea or args.fd_fgbr):
        parser.error('--brp 与 --fgr/--ddbe/--bdfr_v2/--ffusion/--r50_fdf/'
                     '--fd_mfea/--fd_fgbr 互斥（位置消融必须单变量）')
else:
    if args.brp_gate or args.brp_control:
        parser.error('--brp_gate/--brp_control 只在 --brp 1 时有效（没有模块就没有门/对照）')
    if args.brp_levels != '1,2':
        parser.error('--brp_levels 只在 --brp 1 时有效（没有模块就没有级号）')
if args.fd_mfea or args.fd_fgbr:
    # 只接 TransUNet 解码器（--arch baseline）；且与其它解码器改写/融合臂互斥，
    # 保证移植批每个臂只变一个模块
    if args.arch != 'baseline':
        parser.error('--fd_mfea/--fd_fgbr 目前只接了 baseline（R50-TransUNet 解码器）')
    if (args.fgr or args.ffusion or args.bdfr_v2
            or args.r50_fdf != 'none'):
        parser.error('--fd_mfea/--fd_fgbr 与 --fgr/--ffusion/--bdfr_v2/'
                     '--r50_fdf 互斥（单模块移植批只变一个变量）')
if args.cbam:
    # CBAM-only 是 DDBE 的归因对照臂：同一宿主/挂载点，只去掉频带支
    if args.arch != 'baseline' or args.vit_layers != 0:
        parser.error('--cbam 只接 R50+DecoderCup（--arch baseline --vit_layers 0）')
    if args.cbam == 2:
        if not args.bdfr_v2 or args.bdfr_ddbe:
            parser.error('--cbam 2 需要 --bdfr_v2 1 --bdfr_ddbe 0'
                         '（与 lapf DDBE 同解码器、只去掉频带支）')
        conflict = (args.fgr or args.ddbe or args.ffusion
                    or args.r50_fdf != 'none' or args.fd_mfea or args.fd_fgbr
                    or args.brp or args.eff or args.asr or args.dec_wrmm or args.head_hr)
    else:
        conflict = (args.fgr or args.ddbe or args.bdfr_v2 or args.ffusion
                    or args.r50_fdf != 'none' or args.fd_mfea or args.fd_fgbr
                    or args.brp or args.eff or args.asr or args.dec_wrmm or args.head_hr)
    if conflict:
        parser.error('--cbam 与 --fgr/--ddbe/--bdfr_v2/--ffusion/--r50_fdf/'
                     '--fd_mfea/--fd_fgbr/--brp/--eff/--asr/--dec_wrmm/--head_hr '
                     '互斥（单模块臂只变一个变量）')
if args.bdfr_v2 and args.arch != 'baseline':
    parser.error('--bdfr_v2 只接了 TransUNet 解码器（--arch baseline）')
if args.bdfr_v2 and (args.ddbe or args.ffusion):
    parser.error('--bdfr_v2 自带 DDBE×4（concat 解码），不能与 v1 的 --ddbe/--ffusion 同时开')
if args.head_hr:
    if args.arch != 'baseline':
        parser.error('--head_hr 只接了 baseline（R50-TransUNet 解码器）')
    if (args.fgr or args.ffusion or args.bdfr_v2
            or args.r50_fdf != 'none' or args.fd_mfea or args.fd_fgbr):
        parser.error('--head_hr 与 --fgr/--ffusion/--bdfr_v2/--r50_fdf/'
                     '--fd_mfea/--fd_fgbr 互斥（单模块臂只变一个变量）')
if args.main_bl_w < 0:
    parser.error('--main_bl_w 不能为负')
if args.dec_wrmm:
    if args.arch not in ('unet', 'baseline'):
        parser.error('--dec_wrmm 只接了 unet 与 baseline（R50+DecoderCup）的解码器')
    if args.arch == 'baseline' and args.bdfr_v2:
        parser.error('--dec_wrmm 目前只接标准 DecoderCup（--bdfr_v2 1 不支持）')
    if args.asr:
        parser.error('--dec_wrmm 与 --asr 都改解码器上采样算子，不能同开')
elif args.dec_wrmm_op != 'haar':
    parser.error('--dec_wrmm_op 只在 --dec_wrmm 打开时生效')
if args.dec_wrmm_nolf and not args.dec_wrmm:
    parser.error('--dec_wrmm_nolf 只在 --dec_wrmm 打开时生效')
if args.dec_wrmm_nolf and args.dec_wrmm_op == 'lapf':
    parser.error('--dec_wrmm_op lapf 本身就没有低频（全分辨率拉普拉斯幅值），'
                 '不要再加 --dec_wrmm_nolf（重复开关会让快照名虚标）')
if args.sdf != 'none' and args.arch not in ('baseline', 'unet'):
    parser.error('--sdf 只接了 baseline（TransUNet）与 unet 两种解码器')
if args.ds and args.arch not in ('baseline', 'unet'):
    parser.error('--ds 只接了 baseline（标准 DecoderCup）与 unet 两种解码器')
if args.ds and args.bdfr_v2:
    parser.error('--ds 只接标准 DecoderCup，--bdfr_v2 1 的解码器没有中间级辅助头')
if args.ds and args.fds:
    parser.error('--ds 与 --fds 都是深监督、只是级数与权重不同，不能同开')
if args.abl and args.arch != 'baseline':
    parser.error('--abl 只接 --arch baseline（标准 DecoderCup）')
if args.abl and args.bdfr_v2:
    parser.error('--abl 只接标准 DecoderCup，--bdfr_v2 1 的解码器未接方向头')
if args.abl and (args.abl_w < 0 or args.abl_warmup < 0 or args.abl_thr <= 0):
    parser.error('--abl_w/--abl_warmup 必须 >= 0，--abl_thr 必须 > 0')
if args.cons_w < 0:
    parser.error('--cons_w 必须 >= 0')
if getattr(args, 'bl_base', 'ce_dice') != 'ce_dice' and args.loss != 'boundary':
    parser.error('--bl_base 只在 --loss boundary 时有效（默认 ce_dice 保持历史口径）')
if getattr(args, 'bl_sched', 'const') != 'const':
    if args.loss != 'boundary':
        parser.error('--bl_sched 只在 --loss boundary 时有效')
    if not (0.0 <= args.bl_ramp_start <= 1.0):
        parser.error('--bl_ramp_start 必须落在 [0,1]')
    if not (0.0 < args.bl_ramp_frac <= 1.0):
        parser.error('--bl_ramp_frac 必须落在 (0,1]')
    if args.bl_w1 < 0 or args.bl_w0 < 0:
        parser.error('--bl_w0/--bl_w1 必须 >= 0')
if args.bdfr_wave_op != 'haar' and not args.bdfr_v2:
    parser.error('--bdfr_wave_op 只作用于 --bdfr_v2 1 的 DDBEv2（v1 请用 --ddbe_hf_op）')
if args.bdfr_nolf and not args.bdfr_v2:
    parser.error('--bdfr_nolf 只作用于 --bdfr_v2 1 的 DDBEv2')
if args.bdfr_wave_op == 'lapf' and not args.bdfr_nolf:
    parser.error('--bdfr_wave_op lapf 是全分辨率拉普拉斯，必须同时给 --bdfr_nolf 1'
                 '（Eq.4 的 LF 支依赖半分辨率 LL，留不下来）')
if args.ddbe_nolf and not args.ddbe:
    parser.error('--ddbe_nolf 只在 --ddbe N（DDBE v1）打开时生效')
if args.ffusion and not (args.arch == 'baseline'
                         or (args.arch == 'unet' and args.unet_style == 'plain')):
    parser.error('--ffusion 只接了 TransUNet 解码器与标准 U-Net'
                 '（--arch baseline 或 --arch unet --unet_style plain）')
if args.arch == 'pvtbdfr' and (args.fgr or args.raf or args.ddbe or args.bdfr_v2
                               or args.ffusion or args.dec_wrmm or args.unc_gate):
    parser.error('--arch pvtbdfr 自带 DDBE/ACAM，不能再叠加 '
                 '--fgr/--raf/--ddbe/--bdfr_v2/--ffusion/--dec_wrmm/--unc_gate')
if args.arch != 'pvtbdfr' and (args.pvt_acam != 1 or args.pvt_pretrained != 1):
    parser.error('--pvt_pretrained/--pvt_acam 只在 --arch pvtbdfr 时有效')
if args.ffusion and args.bdfr_v2:
    parser.error('--ffusion 与 --bdfr_v2 都替换解码器融合点，不能同开')
if args.asr and args.arch != 'unet':
    parser.error('--asr 只接了 unet 解码器（替换 up_conv，baseline/dual/split 未接）')
if not 0 <= args.vit_layers <= 12:
    parser.error('--vit_layers 取值 0~12（预训练只含 12 层权重，0 = 去掉全局 Transformer 段）')
if args.no_pretrain and not (args.arch == 'baseline'
                             or (args.arch == 'wmren'
                                 and args.wmren_enc in ('r50', 'r50deep', 'r50wrmm', 'r50seq'))):
    parser.error('--no_pretrain 只支持 --arch baseline（A0 家族）与 --arch wmren 的 r50/r50deep/r50wrmm/r50seq 编码器'
                 '（预训练臂的 scratch 对照）：unet/wmren(wrmm) 本来就是随机初始化，'
                 'dual/split 另有 --side_pretrained 控制侧路')
if args.fds and args.arch not in ('dual', 'split'):
    parser.error('--fds 只接了 dual/split 的解码器（baseline/unet 的解码器未挂三级辅助头）')
if args.loss == 'bce_wiou' and args.arch not in ('baseline', 'dual', 'split'):
    parser.error('--loss bce_wiou 只接了 baseline/dual/split（unet 等复现网络未接）')
if args.loss in ('farfp', 'bndsoft', 'cvartail', 'rhd', 'mom', 'bdice', 'bw_ce_dice') and args.domain_loss:
    parser.error('--loss farfp/bndsoft/cvartail/rhd/bw_ce_dice 与 --domain_loss 互斥（否则 domain 分支会静默覆盖）')
if args.loss == 'rhd' and args.rhd_iters < 1:
    parser.error('--rhd_iters 必须 >= 1（0 会让距离项恒为 0）')
if getattr(args, 'rhd_p', 4.0) < 1.0:
    parser.error('--rhd_p 必须 >= 1（1 等价于算术均值，<1 会让最远点的梯度反常放大）')
if getattr(args, 'rhd_profile', 'mean') != 'mean':
    if args.loss != 'rhd':
        parser.error('--rhd_profile 只在 --loss rhd 下生效')
    if getattr(args, 'rhd_term', 'sym') == 'h':
        parser.error('--rhd_profile tail/topk 与 --rhd_term h 互斥（两者都是尾部聚合，叠用会重复计权）')
if getattr(args, 'rhd_profile', 'mean') == 'topk':
    if args.rhd_topk < 1:
        parser.error('--rhd_topk 必须 >= 1')
    if not (0.0 < args.rhd_topk_tau < 1.0):
        parser.error('--rhd_topk_tau 必须在 (0,1) 内')
    if args.rhd_topk_scale <= 0:
        parser.error('--rhd_topk_scale 必须 > 0')
    if getattr(args, 'rhd_gate', 0):
        parser.error('--rhd_profile topk 与 --rhd_gate 互斥（topk 是硬选择，再乘门控会重复计权）')
    if args.rhd_topk_cap <= 0:
        parser.error('--rhd_topk_cap 必须 > 0')
if getattr(args, 'rhd_sched', 'const') != 'const':
    if args.loss != 'rhd':
        parser.error('--rhd_sched 只在 --loss rhd 下生效')
    if not (0.0 <= args.rhd_ramp_start <= 1.0):
        parser.error('--rhd_ramp_start 必须落在 [0,1]')
    if not (0.0 < args.rhd_ramp_frac <= 1.0):
        parser.error('--rhd_ramp_frac 必须落在 (0,1]')
    if args.rhd_w0 < 0:
        parser.error('--rhd_w0 不能为负')
if (getattr(args, 'rhd_topk_shape', 'linear') != 'linear'
        and getattr(args, 'rhd_profile', 'mean') != 'topk'):
    parser.error('--rhd_topk_shape 只在 --loss rhd --rhd_profile topk 下生效')
if abs(float(getattr(args, 'rhd_spacing_yx', 1.0)) - 1.0) > 1e-9:
    if args.loss != 'rhd' or getattr(args, 'rhd_profile', 'mean') != 'topk':
        parser.error('--rhd_spacing_yx 只在 --loss rhd --rhd_profile topk 下生效')
    if float(args.rhd_spacing_yx) <= 0:
        parser.error('--rhd_spacing_yx 必须 > 0')
if args.loss != 'rhd' and args.rhd_base != 'ce_dice':
    parser.error('--rhd_base 只在 --loss rhd 下生效，请同时给 --loss rhd')
if ((getattr(args, 'cbw_lambda', 3.0) != 3.0 or getattr(args, 'cbw_radius', 2) != 2)
        and args.loss != 'bw_ce_dice'
        and not (args.loss == 'rhd' and args.rhd_base == 'bw_ce_dice')):
    parser.error('--cbw_lambda/--cbw_radius 只在 --loss bw_ce_dice 或 '
                 '--loss rhd --rhd_base bw_ce_dice 下生效')
if getattr(args, 'cbw_lambda', 3.0) < 0 or getattr(args, 'cbw_radius', 2) < 0:
    parser.error('--cbw_lambda / --cbw_radius 不能为负')
if args.loss != 'cvartail' and getattr(args, 'tl_base', 'ce_dice') != 'ce_dice':
    parser.error('--tl_base 只在 --loss cvartail 下生效，请同时给 --loss cvartail')
if args.loss != 'rhdcvar' and (args.hyb_w_in != 0.65 or args.hyb_w_far != 0.07
                               or args.hyb_iters != 16 or args.hyb_p != 1.0
                               or args.hyb_q != 0.02):
    parser.error('--hyb_* 只在 --loss rhdcvar 下生效，请同时给 --loss rhdcvar')
if args.loss == 'rhdcvar' and not (0.0 < args.hyb_q <= 1.0):
    parser.error('--hyb_q 必须在 (0, 1] 内')
if args.loss == 'rhdcvar' and args.hyb_p < 1.0:
    parser.error('--hyb_p 必须 >= 1（Lp 聚合的阶数）')
if args.loss == 'tailcvar':
    if args.tc_w_mean < 0 or args.tc_w_tail < 0:
        parser.error('--tc_w_mean / --tc_w_tail 不能为负')
    if not (0.0 < args.tc_q <= 1.0):
        parser.error('--tc_q 必须在 (0, 1] 内')
    if not (0.0 <= args.tc_ema < 1.0):
        parser.error('--tc_ema 必须在 [0, 1) 内')
    if args.tc_warmup < 0:
        parser.error('--tc_warmup 不能为负')
    if args.tc_iters < 1:
        parser.error('--tc_iters 必须 >= 1')
    if args.tc_profile == 'softmax' and args.tc_alpha <= 0:
        parser.error('--tc_alpha 必须 > 0')
    if args.tc_profile == 'topk' and args.tc_topk < 1:
        parser.error('--tc_topk 必须 >= 1')
elif (args.tc_w_mean != 0.5 or args.tc_w_tail != 1.0 or args.tc_q != 0.2
      or args.tc_ema != 0.9 or args.tc_warmup != 10 or args.tc_iters != 6
      or args.tc_profile != 'mean' or args.tc_alpha != 2.0 or args.tc_topk != 64):
    parser.error('--tc_* 只在 --loss tailcvar 下生效，请同时给 --loss tailcvar')
if getattr(args, 'rhd_gate', 0):
    if args.loss != 'rhd':
        parser.error('--rhd_gate 只在 --loss rhd 下生效（它改写的是区域 HD 项的权重图）')
    if not args.fgr:
        parser.error('--rhd_gate 需要 --fgr 1（掩码取自 FGR 的门控高频响应）')
    if args.rhd_gate_gamma < 0:
        parser.error('--rhd_gate_gamma 必须 >= 0（0 等价于关掉门控）')
    if getattr(args, 'cons_w', 0.0) > 0:
        parser.error('--rhd_gate 与 --cons_w 互斥：第二视角前向会覆盖门控掩码')
if args.loss == 'bndsoft':
    if not 0.0 <= args.bnd_eps <= 0.5:
        parser.error('--bnd_eps 必须在 [0, 0.5]（eps>0.5 会把前景软化成背景）')
    if args.bnd_radius < 1:
        parser.error('--bnd_radius 必须 >= 1')
if args.mom_w < 0:
    parser.error('--mom_w 必须 >= 0')
if args.bdice_w < 0:
    parser.error('--bdice_w 必须 >= 0')
if args.bdice_tau < 1:
    parser.error('--bdice_tau 必须 >= 1（0 会让计分带为空）')
if args.bdou_w < 0:
    parser.error('--bdou_w 必须 >= 0')
if not (0.0 <= args.bdou_alpha_floor < 1.0):
    parser.error('--bdou_alpha_floor 必须落在 [0,1)')
if not (0.0 < args.bdou_alpha_max <= 1.0):
    parser.error('--bdou_alpha_max 必须落在 (0,1]')
if args.skelrecall_w < 0:
    parser.error('--skelrecall_w 必须 >= 0')
if args.skelrecall_tube < 0:
    parser.error('--skelrecall_tube 必须 >= 0')
if args.loss == 'sw':
    if not args.sw_mode:
        parser.error('--loss sw 需要 --sw_mode echo/cnr/both')
    if args.dataset != 'Carotid':
        parser.error('--loss sw 只接了 Carotid（权重表按颈动脉切片生成）')
elif args.sw_mode:
    parser.error('--sw_mode 只在 --loss sw 时生效')
if args.loss != 'marzola' and (args.mz_mode != 'cdl' or args.mz_stage1 != 0.25
                               or args.mz_stage2 != 0.50):
    parser.error('--mz_* 只在 --loss marzola 下生效，请同时给 --loss marzola')
if args.loss == 'marzola' and not (0.0 < args.mz_stage1 < args.mz_stage2 < 1.0):
    parser.error('--mz_stage1/--mz_stage2 必须满足 0 < s1 < s2 < 1')
if args.wmren_ablate and args.arch != 'wmren':
    parser.error('--wmren_ablate 只接了 --arch wmren')
if args.wmren_wave_op != 'haar':
    if args.arch != 'wmren':
        parser.error('--wmren_wave_op 只接了 --arch wmren')
    if args.wmren_ablate == 'unet_enc':
        parser.error('--wmren_wave_op 对 unet_enc 无效（四个 WRMM 已被替换）')
    if args.wmren_ablate == 'no_wave':
        parser.error('--wmren_wave_op 与 no_wave 互斥')
if args.wmren_enc in ('r50', 'r50deep', 'r50wrmm', 'r50seq'):
    if args.arch != 'wmren':
        parser.error('--wmren_enc 只接了 --arch wmren')
    if args.wmren_ablate == 'unet_enc':
        parser.error('--wmren_enc %s 的浅层是 R50，没有 WRMM 可换' % args.wmren_enc)
    if args.wmren_enc in ('r50', 'r50deep') and args.wmren_ablate in ('no_wave', 'no_gate', 'no_mlkm'):
        parser.error('--wmren_enc %s 不含 WRMM，不能与 WRMM 级消融共用' % args.wmren_enc)
    if args.wmren_enc == 'r50' and args.wmren_wave_op != 'haar' and not args.wmren_dec_wrmm:
        parser.error('--wmren_enc r50 的编码器没有 WRDM；--wmren_wave_op 必须配合 --wmren_dec_wrmm 才有作用面')

if args.wmren_dec_wrmm:
    if args.arch != 'wmren':
        parser.error('--wmren_dec_wrmm 只接了 --arch wmren')
    if args.wmren_no_wave or args.wmren_no_gate or args.wmren_no_mlkm \
            or args.wmren_ablate in ('no_wave', 'no_gate', 'no_mlkm'):
        parser.error('--wmren_dec_wrmm 暂不与 WRMM 级留一消融叠加（解码器 WRMM 固定完整形态）')
_wr_flags = [('--wmren_no_wave', args.wmren_no_wave),
             ('--wmren_no_gate', args.wmren_no_gate),
             ('--wmren_no_mlkm', args.wmren_no_mlkm)]
if args.wmren_enc in ('r50', 'r50deep') and any(v for _, v in _wr_flags):
    parser.error('--wmren_enc %s 不含完整 WRMM，不能与 WRMM 级消融共用' % args.wmren_enc)
if any(v for _, v in _wr_flags):
    if args.arch != 'wmren':
        parser.error('--wmren_no_wave/--wmren_no_gate/--wmren_no_mlkm 只接了 --arch wmren')
    if sum(1 for _, v in _wr_flags if v) > 1:
        parser.error('--wmren_no_wave/--wmren_no_gate/--wmren_no_mlkm 三者互斥（一次只做留一）')
    if args.wmren_ablate in ('no_wave', 'no_gate', 'no_mlkm', 'unet_enc'):
        parser.error('--wmren_no_wave/--wmren_no_gate/--wmren_no_mlkm 与 --wmren_ablate %s 冲突'
                     % args.wmren_ablate)
    if args.wmren_no_wave and args.wmren_wave_op != 'haar':
        parser.error('--wmren_no_wave 与 --wmren_wave_op 互斥（小波支已去掉）')
if args.ddbe_hf_op != 'haar':
    if not args.ddbe:
        parser.error('--ddbe_hf_op 需要同时给 --ddbe 1~4')
    if args.arch not in ('baseline', 'unet'):
        parser.error('--ddbe_hf_op 只接了 baseline/unet 的 DDBE 挂载面')
if args.ddbe_hf_op == 'lapf' and not args.ddbe_nolf:
    parser.error('--ddbe_hf_op lapf 是全分辨率拉普拉斯（无子带、无上采样），'
                 '必须同时给 --ddbe_nolf 1，否则 LF 支的半分辨率 LL 无处融回')
if args.fdfunet_ablate and args.arch != 'fdfunet':
    parser.error('--fdfunet_ablate 只接了 --arch fdfunet')
if args.fdfunet_ablate and args.fdfunet_variant != 'full':
    parser.error('--fdfunet_ablate 只能叠在完整版上（--fdfunet_variant full）')
if args.arch in ('unet', 'xnet', 'gobletnet', 'wmren', 'fdfunet', 'unetpp', 'deeplabv3p'):
    # 独立复现网络在 forward 内自算小波输入，数据集必须给 1 通道原图
    if args.fusion != 'none':
        parser.error('--fusion 只接了 baseline，unet/unetpp/deeplabv3p 是独立复现网络')
    if args.main_input != 'raw':
        parser.error('--main_input 只接了 dual')
if args.arch == 'split':
    # split 自带完整两路编码器，输入只给 1 通道原图
    if args.fusion != 'none' or args.ddbe:
        parser.error('split 未接 --fusion/--ddbe')
    if args.main_input != 'raw':
        parser.error('--main_input 只接了 dual')
    if args.levels != '1,2,3,4':
        parser.error('split 固定 14² 单点融合，不接受 --levels')


if args.arch == 'ccfr':
    # CCFR 从零训练、只用 1 通道原图，其余融合/损失开关一律不接
    if args.fusion != 'none' or args.ddbe or args.asr \
            or args.fds or args.domain_loss:
        parser.error('ccfr 是独立复现网络，不接受 --fusion/--ddbe/--asr/'
                     '--fds/--domain_loss')
    if args.loss != 'ce_dice':
        parser.error('ccfr 的两阶段损失在 trainer_ccfr 内部定义，不接受 --loss')
    if args.ccfr_nocond and args.ccfr_nounc:
        parser.error('--ccfr_nocond 与 --ccfr_nounc 不同时开（论文消融是分别去掉）')


if __name__ == "__main__":
    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    dataset_name = args.dataset
    dataset_config = {
        'Synapse': {
            'root_path': '../data/Synapse/train_npz',
            'list_dir': './lists/lists_Synapse',
            'num_classes': 9,
        },
        'Carotid': {
            'root_path': r'E:\mkl\code\datasets\Carotid2D',
            'list_dir': './lists/lists_Carotid2D',
            'num_classes': 2,
        },
    }
    args.num_classes = dataset_config[dataset_name]['num_classes']
    args.root_path = args.root_path or dataset_config[dataset_name]['root_path']
    args.list_dir = args.list_dir or dataset_config[dataset_name]['list_dir']
    args.is_pretrain = not bool(args.no_pretrain)
    args.exp = 'TU_' + dataset_name + str(args.img_size)
    snapshot_path = "../model/{}/{}".format(args.exp, 'TU')
    snapshot_path = snapshot_path + '_pretrain' if args.is_pretrain else snapshot_path
    snapshot_path += '_' + args.vit_name
    snapshot_path = snapshot_path + '_skip' + str(args.n_skip)
    if args.vit_layers != 12:
        # 拆支实验 L（--vit_layers 0）必须与 12 层的 A0 分目录
        snapshot_path += '_vitL' + str(args.vit_layers)
    snapshot_path = snapshot_path + '_vitpatch' + str(args.vit_patches_size) if args.vit_patches_size!=16 else snapshot_path
    snapshot_path = snapshot_path+'_'+str(args.max_iterations)[0:2]+'k' if args.max_iterations != 30000 else snapshot_path
    snapshot_path = snapshot_path + '_epo' +str(args.max_epochs) if args.max_epochs != 30 else snapshot_path
    snapshot_path = snapshot_path+'_bs'+str(args.batch_size)
    if args.grad_accum > 1:
        snapshot_path += '_ga' + str(args.grad_accum)
    snapshot_path = snapshot_path + '_lr' + str(args.base_lr) if args.base_lr != 0.01 else snapshot_path
    snapshot_path = snapshot_path + '_'+str(args.img_size)
    snapshot_path = snapshot_path + '_s' + str(args.seed) if args.seed != 1234 else snapshot_path
    if dataset_name == 'Carotid':
        snapshot_path = snapshot_path + '_' + args.subset
        if args.fusion != 'none':
            snapshot_path += '_' + args.fusion
        if args.ddbe:
            # 快照名必须反映真实配置（status.md 3.3：名不副实 = 新旧权重混目录）
            snapshot_path += '_ddbe' + str(args.ddbe)
            if args.ddbe_hf_op != 'haar':
                snapshot_path += '_ddhf' + args.ddbe_hf_op
            if args.ddbe_nolf:
                snapshot_path += '_nolf'
        if args.bdfr_v2:
            # BDFR-Net 忠实版：ACAM 已于 2026-11-20 移除。_na 作为固定后缀保留，
            # 与 2026-11-07 以来的 no-ACAM 快照名（_bdfr2_na_bwlap 等）保持一致。
            snapshot_path += '_bdfr2_na'
            if not args.bdfr_ddbe:
                snapshot_path += '_nod'
            if args.bdfr_wave_op != 'haar':
                snapshot_path += '_bw' + args.bdfr_wave_op
            if args.bdfr_nolf:
                snapshot_path += '_bwnolf'
        if args.ffusion:
            snapshot_path += '_ff'
        if args.asr:
            # v1（分组共享核 8 组）为 _asr；v2 逐通道核 + 软偏移，必须分目录
            snapshot_path += '_asr2'
        if args.r50_fdf != 'none':
            snapshot_path += '_r50fdf_' + {'drdac': 'dr', 'drdac_mfdf': 'mf', 'full': 'full'}[args.r50_fdf]
        if args.fgr:
            # whole 沿用历史段名 _fgr；band 是新算子档（FBGR），必须分目录
            if getattr(args, 'fgr_v3', 0):
                # v3 替代式三源融合与 v1/自娱档分目录；agg/无m/残差各加后缀
                snapshot_path += ('_fgrv3' + ('a' if args.fgr_ctx == 'agg' else '')
                                  + ('' if args.fgr_gate_m else 'nm')
                                  + ('r' if args.fgr_residual else ''))
            elif getattr(args, 'fgr_cross', 0) or getattr(args, 'fgr_cross_diff', 0):
                # FGR-Cross（跨路频带分工）与自娱式 FGR 不能混目录
                snapshot_path += ('_fgrx' if args.fgr_cross_diff
                                  else '_fgrc') + ('' if args.fgr_mode == 'whole' else 'b') \
                                 + ('_lf' if args.fgr_band == 'lapf' else 'sp')
            elif args.fgr_band == 'split':
                # split 档单独后缀，避免覆盖历史 split 快照
                snapshot_path += '_fgrsp'
            elif args.fgr_band == 'lapf':
                # lapf 直通档与 split 档必须分目录（同 _fgr 前缀会把两档混成一类）
                snapshot_path += '_fgrlf'
            elif args.fgr_mode == 'band':
                snapshot_path += '_fgrb'
            elif args.fgr_pos == 'enc':
                snapshot_path += '_fgre'
            elif args.fgr_pos == 'skip':
                snapshot_path += '_fgrs'
            else:
                snapshot_path += '_fgr'
        if args.unc_gate:
            # 不确定性门与宿主分开目录；非默认 ew/floor 也要进后缀，避免不同档互相覆盖
            snapshot_path += '_ug'
            if abs(float(args.unc_gate_ew) - 0.5) > 1e-12:
                snapshot_path += 'ew%g' % args.unc_gate_ew
            if abs(float(args.unc_gate_mfloor) - 0.1) > 1e-12:
                snapshot_path += 'mf%g' % args.unc_gate_mfloor
        if args.raf:
            # 区域权重融合单独目录；非默认公共通道/网格要带在后缀里
            snapshot_path += '_raf'
            if int(args.raf_c) != 32 or int(args.raf_pool) != 28:
                snapshot_path += 'c%dp%d' % (args.raf_c, args.raf_pool)
        if args.fgr_ddbe_couple:
            # 耦合臂与「各挂其位」组合臂参数量相同但接口不同，必须分目录
            snapshot_path += '_cpl'
        if getattr(args, 'freeze', 'none') != 'none':
            # 冻结档是训练协议差异，读数与联合训练不能混目录（同参数量、不同梯度）
            snapshot_path += '_fz' + args.freeze.replace('_', '')
            if abs(float(args.freeze_lr) - 1e-3) > 1e-12:
                snapshot_path += '_lrfz%g' % args.freeze_lr
        if args.brp:
            # 编码器分带重投影：级号必须进目录（浅 12 / 深 34 / 四级 1234），
            # 跨级门与随机频带对照各占一位后缀，否则同参数量的臂会互相覆盖
            snapshot_path += '_brp' + str(args.brp_levels).replace(',', '').replace(' ', '')
            if args.brp_gate:
                snapshot_path += 'g'
            if args.brp_control:
                snapshot_path += 'ctl'
        if args.eff:
            # EFF-v2 的两条改动必须分目录（band 多 +960 参数，lf 差分换内容）
            snapshot_path += '_eff'
            if args.eff_mode == 'band':
                snapshot_path += 'b'
            if args.eff_lfdiff:
                snapshot_path += 'd'
        if args.fd_mfea:
            snapshot_path += '_fdmfea'
        if args.fd_fgbr:
            snapshot_path += '_fdfgbr'
        if args.cbam:
            snapshot_path += '_cbam' + str(args.cbam)
        if args.domain_loss:
            # 损失口径不同必须分目录，否则与 0.5CE+0.5Dice 的权重混在一起
            snapshot_path += '_dl'
            # 扫参时非默认超参必须进目录名，否则多次 sweep 互相覆盖
            dl_tag = 'L%sR%dA%sF%sM%d' % (args.dl_lambda, args.dl_radius,
                                          args.dl_area_w, args.dl_far_w, args.dl_margin)
            if dl_tag != 'L3.0R2A0.05F0.1M10':
                snapshot_path += dl_tag
        if args.loss != 'ce_dice':
            # 任何非 §0 损失都必须与 0.5CE+0.5Dice 的权重分目录（避免写进 A0 目录）
            snapshot_path += '_l' + args.loss.replace('_', '')
            # 扫参时非默认超参必须进目录名，否则多次 sweep 互相覆盖
            if args.loss == 'farfp' and (args.far_w != 0.1 or args.far_margin != 10):
                snapshot_path += '_F%sM%d' % (args.far_w, args.far_margin)
            if args.loss == 'bndsoft' and (args.bnd_eps != 0.25 or args.bnd_radius != 1):
                snapshot_path += '_E%sR%d' % (args.bnd_eps, args.bnd_radius)
            if args.loss == 'bw_ce_dice' and (args.cbw_lambda != 3.0 or args.cbw_radius != 2):
                # 扫参时非默认 λ/radius 必须进目录名，避免同损失多次 sweep 互相覆盖
                snapshot_path += '_L%sR%d' % (args.cbw_lambda, args.cbw_radius)
            if args.loss == 'cvartail':
                snapshot_path += '_W%sQ%sA%s' % (args.tl_w, args.tl_q, args.tl_area_w)
                if getattr(args, 'tl_base', 'ce_dice') != 'ce_dice':
                    # A0 基础项之上的 cvartail 与历史 0.5CE+0.5Dice 版本绝不能混目录
                    snapshot_path += '_' + args.tl_base.replace('_', '')
            if args.loss == 'rhd':
                # topk 剖面走精确 EDT，不用软腐蚀，iters 不参与计算 → 不写进目录名，
                # 否则 I2/I6 会让人误以为两臂窗口不同（实际逐位相同）
                if getattr(args, 'rhd_profile', 'mean') == 'topk':
                    snapshot_path += '_T%sW%s' % (args.rhd_term, args.rhd_w)
                else:
                    snapshot_path += '_T%sW%sI%d' % (args.rhd_term, args.rhd_w, args.rhd_iters)
                if args.rhd_base != 'ce_dice':
                    # A0 基础项之上的 RHD 与历史 0.5CE+0.5Dice 版本绝不能混目录
                    snapshot_path += '_' + args.rhd_base.replace('_', '')
                    if args.rhd_base == 'bw_ce_dice' and (args.cbw_lambda != 3.0 or args.cbw_radius != 2):
                        snapshot_path += '_L%sR%d' % (args.cbw_lambda, args.cbw_radius)
                if getattr(args, 'rhd_gate', 0):
                    # 门控加权版必须与无门版分目录（同一格成对对照）
                    snapshot_path += '_gG%s' % args.rhd_gate_gamma
                if getattr(args, 'rhd_sched', 'const') != 'const':
                    _w1 = args.rhd_w if args.rhd_w1 < 0 else args.rhd_w1
                    snapshot_path += '_rsch%s_W%s-%s_s%s_f%s' % (
                        args.rhd_sched, args.rhd_w0, _w1,
                        str(args.rhd_ramp_start).replace('.', 'p'),
                        str(args.rhd_ramp_frac).replace('.', 'p'))
                if getattr(args, 'rhd_profile', 'mean') != 'mean':
                    # tail / topk 剖面与论文均值口径分目录（同一格成对对照）
                    if args.rhd_profile == 'topk':
                        snapshot_path += '_PtopkK%dT%sS%s' % (
                            args.rhd_topk, str(args.rhd_topk_tau).replace('.', 'p'),
                            str(args.rhd_topk_scale).replace('.', 'p'))
                        if getattr(args, 'rhd_topk_shape', 'linear') != 'linear':
                            snapshot_path += '_Sh%s' % args.rhd_topk_shape
                            if args.rhd_topk_shape == 'cap':
                                snapshot_path += '%s' % str(args.rhd_topk_cap).replace('.', 'p')
                    else:
                        snapshot_path += '_P%s%s' % (args.rhd_profile,
                                                     str(args.rhd_p).replace('.', 'p'))
            if args.loss == 'rhdcvar':
                snapshot_path += '_hybI%dP%sQ%sWin%sWfar%s' % (
                    args.hyb_iters, str(args.hyb_p).replace('.', 'p'),
                    args.hyb_q, args.hyb_w_in, args.hyb_w_far)
            if args.loss == 'tailcvar':
                snapshot_path += '_TCm%sWt%sQ%sE%sWU%dI%d' % (
                    args.tc_w_mean, args.tc_w_tail, args.tc_q,
                    args.tc_ema, args.tc_warmup, args.tc_iters)
                if args.tc_profile != 'mean':
                    snapshot_path += '_P%s' % args.tc_profile
                    if args.tc_profile == 'softmax':
                        snapshot_path += 'A%s' % str(args.tc_alpha).replace('.', 'p')
                    elif args.tc_profile == 'topk':
                        snapshot_path += 'K%d' % args.tc_topk
            if args.loss == 'boundary' and args.bl_w != 5.0:
                snapshot_path += '_B%s' % args.bl_w
            if args.loss == 'boundary' and getattr(args, 'bl_base', 'ce_dice') != 'ce_dice':
                # A0 基础项之上的 Boundary 必须与历史 0.5CE+0.5Dice 版分目录
                snapshot_path += '_' + args.bl_base.replace('_', '')
            if args.loss == 'boundary' and getattr(args, 'bl_sched', 'const') != 'const':
                # 动态权重臂与固定权重臂必须分目录（同格成对对照）
                snapshot_path += '_blsch%s_W%s-%s' % (args.bl_sched, args.bl_w0, args.bl_w1)
            if args.loss == 'mom' and args.mom_w != 1.0:
                snapshot_path += '_W%s' % args.mom_w
            if args.loss == 'bdice':
                snapshot_path += '_T%dW%s' % (args.bdice_tau, args.bdice_w)
            if args.loss == 'bdou':
                snapshot_path += '_W%s' % args.bdou_w
            if args.loss == 'skelrecall':
                snapshot_path += '_T%dW%s' % (args.skelrecall_tube, args.skelrecall_w)
            if args.loss == 'sw':
                snapshot_path += '_sw' + args.sw_mode
            if args.loss == 'chamfer':
                snapshot_path += '_M%sW%s' % (args.chamfer_mode, args.chamfer_w)
                if args.chamfer_tau > 0:
                    snapshot_path += '_T%s' % args.chamfer_tau
            if args.loss == 'cpd':
                snapshot_path += '_S%sW%sO%s' % (
                    args.cpd_sigma, args.cpd_w, args.cpd_outlier)
        if args.arch in ('unet', 'xnet', 'gobletnet', 'wmren', 'fdfunet', 'unetpp',
                         'deeplabv3p', 'pvtbdfr', 'swinunet', 'segnetunet'):
            if args.arch == 'unet' and args.unet_style == 'plain':
                # 标准 U-Net 宿主单独分目录（残差版快照一律归 _unet，不互相覆盖）
                snapshot_path += '_punet'
                if args.unet_base != 64:
                    snapshot_path += '_c%d' % args.unet_base
                if args.enc_conv != 'std':
                    snapshot_path += '_ec' + args.enc_conv
                if args.dec_conv != 'std':
                    snapshot_path += '_dc' + args.dec_conv
            else:
                snapshot_path += '_' + args.arch
            if args.arch == 'fdfunet' and args.fdfunet_variant != 'full':
                snapshot_path += '_' + args.fdfunet_variant
            if args.arch == 'fdfunet' and args.fdfunet_ablate:
                # 减法消融必须与完整版分目录（_abnodrdac / _abnomfdf / _abnoasca）
                snapshot_path += '_ab' + args.fdfunet_ablate.replace('_', '')
            if args.arch == 'wmren' and args.wmren_ablate:
                # 模块归因消融必须与完整版分目录
                snapshot_path += '_ab' + args.wmren_ablate.replace('_', '')
            if args.arch == 'wmren' and args.wmren_wave_op != 'haar':
                # 算子替换必须与 Haar 版分目录
                snapshot_path += '_wo' + args.wmren_wave_op
            if args.arch == 'wmren' and args.wmren_no_wave:
                snapshot_path += '_nw'
            if args.arch == 'wmren' and args.wmren_no_gate:
                snapshot_path += '_ng'
            if args.arch == 'wmren' and args.wmren_no_mlkm:
                snapshot_path += '_nm'
            if args.arch == 'wmren' and args.wmren_enc == 'r50':
                snapshot_path += '_encr50'
            if args.arch == 'wmren' and args.wmren_enc == 'r50deep':
                snapshot_path += '_encr50deep'
            if args.arch == 'wmren' and args.wmren_enc == 'r50wrmm':
                snapshot_path += '_encr50wrmm'
            if args.arch == 'wmren' and args.wmren_enc == 'r50seq':
                snapshot_path += '_encr50seq'
            if args.arch == 'wmren' and args.wmren_dec_wrmm:
                # 解码器 WRMM 与编码器臂必须分目录：同一编码器下 0/1/2/3 是不同权重
                snapshot_path += '_dwrmm' + str(args.wmren_dec_wrmm)
            if args.tag:
                snapshot_path += '_' + args.tag
        if args.arch == 'baseline' and args.tag:
            # baseline 分支此前没接 --tag（只有 unet/wmren 等接了），
            # 导致同类实验只能靠 sw_mode 区分、不同权重表会写进同一目录互相覆盖
            snapshot_path += '_' + args.tag
        if args.arch == 'dual':
            # 双骨干自己从原图算子带，数据集只给 1 通道
            snapshot_path += '_dual_L' + args.levels.replace(',', '') + '_' + args.fuse_op
            if args.cross_scale:
                snapshot_path += '_cs'
            if not args.bidir:
                snapshot_path += '_uni'
            if args.main_input=='ll':
                snapshot_path += '_mainLL'
            if not args.side_pretrained:
                snapshot_path += '_sp0'
            if args.fds:
                snapshot_path += '_fds'
            if args.tag:
                snapshot_path += '_' + args.tag
        if args.arch == 'split':
            # 局部/全局分离 + 14² 单点融合；算子名必须进目录（同一 arch 多算子对照）
            snapshot_path += '_split_' + args.fuse_op
            if args.fds:
                snapshot_path += '_fds'
            if args.tag:
                snapshot_path += '_' + args.tag
        if args.arch == 'ccfr':
            # 两阶段复现：_ccfr；只跑 stage2 的消融另立目录，权重不互相覆盖
            snapshot_path += '_ccfr'
            if args.ccfr_pretrain:
                # 预训练 R50 编码器版本，与从零版本的权重绝不能混目录
                snapshot_path += '_pr50'
            if args.ccfr_stage == '2':
                snapshot_path += '_s2'
            if args.ccfr_nocond:
                snapshot_path += '_nocond'
            if args.ccfr_nounc:
                snapshot_path += '_nounc'
            if args.ccfr_noattn:
                snapshot_path += '_noattn'
            if args.flow_base != 32 or (not args.ccfr_pretrain and args.ccfr_base != 56):
                snapshot_path += '_b%df%d' % (args.ccfr_base, args.flow_base)
            if args.tag:
                snapshot_path += '_' + args.tag
        if args.arch == 'weaveseg':
            # 四行消融只差 ASR/ICW 开关，变体名必须进目录，否则四行互相覆盖
            if args.weave_asr and args.weave_icw:
                variant = 'full'
            elif args.weave_asr:
                variant = 'noicw'
            elif args.weave_icw:
                variant = 'noasr'
            else:
                variant = 'base'
            snapshot_path += '_weave_' + variant
            if args.tag:
                snapshot_path += '_' + args.tag

        if 'lists_Carotid_dev' in args.list_dir.replace('\\', '/'):
            # 快筛子集的结果绝不能和全量结果混在一起
            snapshot_path += '_dev'
        if 'lists_Carotid2D_union' in args.list_dir.replace('\\', '/'):
            # 多中心联合训练（SPARC 350 + Zhongnan 448），必须与单中心 A0 分目录
            snapshot_path += '_mcUnion'
        if 'lists_Carotid2D' in args.list_dir.replace('\\', '/'):
            snapshot_path+='_c2d'
        if args.head_hr:
            # 224 全分辨率证据支路单独分目录，不能与基线快照混用
            snapshot_path += '_hr'
        if args.main_bl_w > 0:
            # 主头也加边界损失的臂单独分目录
            snapshot_path += '_mbw%s' % args.main_bl_w
        if args.sdf != 'none':
            # 连续界面表示（距离场）单独分目录；aux/out 两种接法不能互相覆盖
            snapshot_path += '_sdf' + args.sdf
            if args.sdf_w != 1.0 or args.sdf_tau != 12.0:
                snapshot_path += '_w%sT%s' % (args.sdf_w, args.sdf_tau)
        if args.ds:
            # 多尺度深监督单独分目录（逐级叠加臂靠后缀区分）
            snapshot_path += '_ds'
        if args.abl:
            # ABL 单独分目录；非默认超参进名字，避免扫参互相覆盖
            snapshot_path += '_abl'
            if args.abl_w != 0.2 or args.abl_warmup != 10 or args.abl_thr != 0.1:
                snapshot_path += 'w%g_u%d_t%g' % (args.abl_w, args.abl_warmup, args.abl_thr)
        if args.dec_wrmm:
            # 解码器 WRMM 单独分目录；档位与算子替换各自进名字，避免互相覆盖
            snapshot_path += '_dwrmm%d' % args.dec_wrmm
            if args.dec_wrmm_op != 'haar':
                snapshot_path += '_' + args.dec_wrmm_op
            if args.dec_wrmm_mlkm:
                # 完整 WRMM（WRDM → MLKM）vs 只有 WRDM：必须分目录
                snapshot_path += '_mlkm'
            if args.dec_wrmm_nolf:
                # 丢掉低频 LL 的两分支臂单独分目录（可与 mlkm 叠加）
                snapshot_path += '_nolf'
        if args.cons_w > 0:
            # 斑点扰动一致性单独分目录；控制臂（不扰动）也必须与扰动臂分开
            snapshot_path += '_cons_w%g_s%g' % (args.cons_w, args.cons_sigma)
            if args.cons_off:
                snapshot_path += '_ctrl'
        if args.align_proto:
            # 对齐口径的数据管线（min-max + cv2 cubic + 强增强）必须单独分目录
            snapshot_path += '_align'
        if getattr(args, 'a0_prep', 0):
            # A0 口径（resize 先 + 双线性 + 分位 min-max + 温和增强）单独分目录
            snapshot_path += '_a0rec'
        if getattr(args, 'optim', 'sgd') != 'sgd':
            # 优化器口径不同（AdamW/Adam 与历史 SGD 臂）不能混目录
            snapshot_path += '_' + args.optim
        if args.clip_grad > 0:
            snapshot_path += '_clip%g' % args.clip_grad

    # 2026-11-30：路径长度护栏。此前只做了 abspath（折掉 '..'），但目录全路径仍可到 219+
    # 字符，再拼上子项 "/log/events.out.tfevents.<时间戳>.<主机名>"（约 45 字符）就越过
    # MAX_PATH 260，tensorboardX 建得出目录却开不了 events 文件，整条臂启动即崩（sched 两臂）。
    # 现在统一由 shorten_dir_path 把目录压进预算（超长才截断，中间换 8 位哈希保唯一），
    # 建目录走 makedirs_long（失败再用 '\\?\' 扩展前缀重试），张量板写入另有降级兜底。
    snapshot_path = os.path.abspath(snapshot_path)
    snapshot_path = shorten_dir_path(snapshot_path)
    makedirs_long(snapshot_path)
    config_vit = CONFIGS_ViT_seg[args.vit_name]
    config_vit.n_classes = args.num_classes
    config_vit.n_skip = args.n_skip
    config_vit.transformer.num_layers = args.vit_layers
    if args.vit_name.find('R50') != -1:
        config_vit.patches.grid = (int(args.img_size / args.vit_patches_size), int(args.img_size / args.vit_patches_size))
    if args.arch == 'dual':
        from networks.dual_encoder_model import DualEncoderTransUNet
        net = DualEncoderTransUNet(config_vit, img_size=args.img_size,
                                   num_classes=config_vit.n_classes,
                                   levels=args.levels, fuse_op=args.fuse_op,
                                   window=args.window, dk_ratio=args.dk_ratio,
                                   bidir=bool(args.bidir),
                                   side_pretrained=bool(args.side_pretrained),
                                   cross_scale=bool(args.cross_scale),
                                   main_input=args.main_input,
                                   fds=bool(args.fds)).cuda()
    elif args.arch == 'split':
        # 局部 R50 与全局 ViT-B/16 并联，仅 14² 单点融合
        from networks.split_encoder_model import SplitLocalGlobalTransUNet
        net = SplitLocalGlobalTransUNet(config_vit, img_size=args.img_size,
                                        num_classes=config_vit.n_classes,
                                        fuse_op=args.fuse_op, window=args.window,
                                        dk_ratio=args.dk_ratio,
                                        bidir=bool(args.bidir),
                                        fds=bool(args.fds)).cuda()
    elif args.arch == 'unet':
        # 纯卷积 U-Net 宿主：2026-11-21 起默认标准 U-Net（--unet_style plain），
        # --unet_style res 保留旧的残差版，只为复现历史读数。
        if args.unet_style == 'plain':
            from networks.unet import PlainUNet as _UNetCls
            _extra = dict(base_channel=args.unet_base, enc_conv=args.enc_conv,
                          dec_conv=args.dec_conv)
        else:
            from networks.unet import UNet as _UNetCls
            _extra = {}
        _unc = (dict(unc_gate=bool(args.unc_gate), unc_gate_ew=args.unc_gate_ew,
                     unc_gate_mfloor=args.unc_gate_mfloor)
                if args.unet_style == 'plain' else {})
        _raf = (dict(raf=bool(args.raf), raf_c=args.raf_c, raf_pool=args.raf_pool)
                if args.unet_style == 'plain' else {})
        _ff = (dict(ffusion=bool(args.ffusion))
               if args.unet_style == 'plain' else {})
        net = _UNetCls(in_channels=1, num_classes=args.num_classes, **_extra, **_unc,
                   **_raf, **_ff,
                   ddbe_level=args.ddbe,
                   asr=bool(args.asr), ddbe_hf_op=args.ddbe_hf_op,
                   ddbe_nolf=bool(args.ddbe_nolf),
                   fgr=bool(args.fgr), fgr_mode=args.fgr_mode,
                   fgr_pos=args.fgr_pos,
                   fgr_cross=bool(args.fgr_cross), fgr_cross_diff=bool(args.fgr_cross_diff),
                   fgr_band=args.fgr_band,
                   fgr_v3=bool(args.fgr_v3), fgr_ctx=args.fgr_ctx,
                   fgr_gate_m=bool(args.fgr_gate_m), fgr_residual=bool(args.fgr_residual),
                   couple=bool(args.fgr_ddbe_couple), eff=bool(args.eff),
                   eff_mode=args.eff_mode, eff_lfdiff=bool(args.eff_lfdiff),
                   sdf=args.sdf, sdf_tau=args.sdf_tau, ds=bool(args.ds),
                   dec_wrmm=args.dec_wrmm, dec_wrmm_op=args.dec_wrmm_op,
                   dec_wrmm_mlkm=args.dec_wrmm_mlkm, dec_wrmm_nolf=args.dec_wrmm_nolf)
        net = net.cuda()
    elif args.arch == 'pvtbdfr':
        # BDFR-Net 的论文原骨干版本：PVTv2-B2（ImageNet 预训练）+ DDBE×4 + ACAM
        from networks.bdfr_pvt import BDFRPvt
        net = BDFRPvt(num_classes=args.num_classes,
                      pretrained=bool(args.pvt_pretrained),
                      acam=bool(args.pvt_acam)).cuda()
    elif args.arch == 'swinunet':
        # Swin-UNet（Cao et al. 2022）：Swin-T 编码 + patch-expanding 解码，
        # 预训练权重来自 ImageNet（首层 patch embed 按通道求和适配单通道）
        from networks.swin_unet import SwinUNet
        net = SwinUNet(in_channels=1, num_classes=args.num_classes,
                       pretrained=True).cuda()
    elif args.arch == 'segnetunet':
        # SegNet-U-Net：VGG16-BN 编码（ImageNet 预训练）+ U-Net 解码
        from networks.segnet_unet import SegNetUNet
        net = SegNetUNet(in_channels=1, num_classes=args.num_classes,
                         pretrained=True).cuda()
    elif args.arch == 'weaveseg':
        # WeaveSeg（ICCV 2025）：U-Net 底座 + ASR + ICW，返回 {'out','sf','sb','su'}
        from networks.weaveseg import WeaveSeg
        levels = tuple(int(v) for v in args.weave_asr_levels.split(',') if v.strip() != '')
        net = WeaveSeg(in_channels=1, num_classes=args.num_classes,
                       asr=bool(args.weave_asr), icw=bool(args.weave_icw),
                       asr_levels=levels, iters=args.weave_iters,
                       k=args.weave_k).cuda()
    elif args.arch == 'wmren':
        # WMREN 骨架替换：4×WRMM（WRDM + MLKM）编码 + 3×REM 解码（U-Net 底座 60.3M → 58.1M）
        from networks.unet_wmren import UNetWMREN
        net = UNetWMREN(in_channels=1, num_classes=args.num_classes,
                        ablate=args.wmren_ablate or None,
                        wave_op=args.wmren_wave_op,
                        no_wave=bool(args.wmren_no_wave),
                        no_gate=bool(args.wmren_no_gate),
                        no_mlkm=bool(args.wmren_no_mlkm),
                        enc=args.wmren_enc,
                        dec_wrmm=int(args.wmren_dec_wrmm)).cuda()
    elif args.arch == 'ccfr':
        # 两阶段复现：EA-Net（边缘感知 U-Net）+ rectified flow 精修头
        from networks.ccfr import CCFR
        net = CCFR(num_classes=args.num_classes, base=args.ccfr_base,
                   flow_base=args.flow_base, steps=args.flow_steps,
                   cond=not bool(args.ccfr_nocond), unc=not bool(args.ccfr_nounc),
                   alpha=args.flow_alpha, m_floor=args.ccfr_mfloor,
                   m_edge_w=args.ccfr_medgew, img_size=args.img_size,
                   pretrain=bool(args.ccfr_pretrain),
                   noattn=bool(args.ccfr_noattn)).cuda()
        if args.ccfr_pretrain:
            # 只载 R50 部分；解码器/边缘支/flow 头仍从零（论文也是从零）
            n_units = net.ea.load_pretrained(np.load(config_vit.pretrained_path))
            print("[ccfr] EA-Net encoder <- %s (%d bottleneck units)"
                  % (config_vit.pretrained_path, n_units))
    elif args.arch == 'fdfunet':
        # Neural Networks 2024 多尺度频率滤波网络：UNet* 5 级 + DRDAC + 每级 FEM(MFDF+ASCA)
        from networks.fdfunet import FDFUNet
        full = args.fdfunet_variant == 'full'
        net = FDFUNet(in_channels=1, num_classes=args.num_classes,
                      img_size=args.img_size,
                      use_drdac=full and args.fdfunet_ablate != 'no_drdac',
                      use_mfdf=full and args.fdfunet_ablate != 'no_mfdf',
                      use_asca=full and args.fdfunet_ablate != 'no_asca').cuda()
    elif args.arch == 'unetpp':
        # Zhou et al. 2018 UNet++：5 尺度嵌套密集跳连，只输出最终 logits
        from networks.unetpp import UNetPP
        net = UNetPP(in_channels=1, num_classes=args.num_classes,
                     ds=bool(args.unetpp_ds)).cuda()
    elif args.arch == 'xnet':
        # XNet（ICCV 2023）：小波低/高频双支 + X 形融合，返回 (out_lf, out_hf)
        from networks.xnet import XNet
        net = XNet(in_channels=1, num_classes=args.num_classes).cuda()
    elif args.arch == 'gobletnet':
        # GobletNet（TMI 2024）：语义 + HF 双编码器，FAM 四级融合，单输出
        from networks.gobletnet import GobletNet
        net = GobletNet(in_channels=1, num_classes=args.num_classes,
                        hf_lambda=args.hf_lambda).cuda()
    elif args.arch == 'deeplabv3p':
        # TorchVision DeepLabv3+（ResNet50 + ASPP，ImageNet 预训练主干）
        from networks.deeplabv3p import DeepLabV3Plus
        net = DeepLabV3Plus(in_channels=1, num_classes=args.num_classes,
                            output_stride=int(args.deeplab_os)).cuda()
    elif args.fusion != 'none':
        from networks.wavelet_model import WaveletTransUNet
        net = WaveletTransUNet(config_vit, img_size=args.img_size,
                               num_classes=config_vit.n_classes,
                               fusion=args.fusion, heads=args.heads).cuda()
    else:
        net = ViT_seg(config_vit, img_size=args.img_size, num_classes=config_vit.n_classes,
                      ddbe_level=args.ddbe,
                      ddbe_hf_op=args.ddbe_hf_op,
                      ddbe_nolf=bool(args.ddbe_nolf),
                      bdfr_v2=bool(args.bdfr_v2), bdfr_ddbe=bool(args.bdfr_ddbe),
                      bdfr_wave_op=args.bdfr_wave_op,
                      bdfr_nolf=bool(args.bdfr_nolf),
                      ffusion=bool(args.ffusion),
                      r50_fdf=args.r50_fdf, fgr=bool(args.fgr),
                      fgr_mode=args.fgr_mode, fgr_pos=args.fgr_pos,
                      fgr_cross=bool(args.fgr_cross), fgr_cross_diff=bool(args.fgr_cross_diff),
                      fgr_band=args.fgr_band,
                      fgr_v3=bool(args.fgr_v3), fgr_ctx=args.fgr_ctx,
                      fgr_gate_m=bool(args.fgr_gate_m), fgr_residual=bool(args.fgr_residual),
                      brp=bool(args.brp), brp_levels=args.brp_levels,
                      brp_gate=bool(args.brp_gate), brp_control=bool(args.brp_control),
                      fd_mfea=bool(args.fd_mfea), fd_fgbr=bool(args.fd_fgbr),
                      cbam=args.cbam,
                      head_hr=bool(args.head_hr),
                      sdf=args.sdf, sdf_tau=args.sdf_tau,
                      ds=bool(args.ds), abl=bool(args.abl),
                      dec_wrmm=args.dec_wrmm, dec_wrmm_op=args.dec_wrmm_op,
                   dec_wrmm_mlkm=args.dec_wrmm_mlkm, dec_wrmm_nolf=args.dec_wrmm_nolf,
                      unc_gate=bool(args.unc_gate), unc_gate_ew=args.unc_gate_ew,
                   unc_gate_mfloor=args.unc_gate_mfloor,
                   raf=bool(args.raf), raf_c=args.raf_c, raf_pool=args.raf_pool).cuda()
    if args.arch not in ('ccfr', 'xnet', 'gobletnet', 'swinunet', 'segnetunet') and not args.no_pretrain:
        if args.arch == 'wmren' and args.wmren_enc in ('r50', 'r50deep', 'r50wrmm', 'r50seq'):
            # wmren 的 load_from 是空操作（WRMM 无可迁移形状）；R50 编码器臂单独吃 R50 那部分权重
            net.load_r50(weights=np.load(config_vit.pretrained_path))
        else:
            net.load_from(weights=np.load(config_vit.pretrained_path))

    # 阶段一权重（ROST 两阶段）：必须在上面的 load_from 之后覆写，
    # 且只允许改写器那几层缺失——其余任何缺失/多余都说明结构与阶段一的模型对不上
    if getattr(args, 'init_ckpt', ''):
        _sd = torch.load(args.init_ckpt, map_location='cpu')
        if isinstance(_sd, dict) and 'state_dict' in _sd:
            _sd = _sd['state_dict']
        _sd = {(k[7:] if k.startswith('module.') else k): v for k, v in _sd.items()}
        _missing, _unexpected = net.load_state_dict(_sd, strict=False)
        _bad = [k for k in _missing if not ('fgr_modules.' in k or 'fgr_all.' in k)]
        print('[init_ckpt] %s | missing=%d（非改写器 %d）| unexpected=%d'
              % (args.init_ckpt, len(_missing), len(_bad), len(_unexpected)))
        if _bad or _unexpected:
            raise RuntimeError('[init_ckpt] 结构对不上：非改写器缺失 %s ；多余 %s'
                               % (_bad[:5], list(_unexpected)[:5]))

    # 冻结档：只动 requires_grad，前向图不变
    if getattr(args, 'freeze', 'none') != 'none':
        from trainer import apply_freeze
        apply_freeze(net, args.freeze)

    # 仅测试模式：加载已有权重，评估后处理对指标的影响（不训练）
    if getattr(args, 'eval_ckpt', ''):
        from trainer import eval_checkpoint_postproc
        eval_checkpoint_postproc(args, net)
        raise SystemExit(0)

    trainer = {'Synapse': trainer_synapse, 'Carotid': trainer_synapse,}
    if args.arch == 'ccfr':
        from trainer_ccfr import trainer_ccfr
        trainer_ccfr(args, net, snapshot_path)
    else:
        trainer[dataset_name](args, net, snapshot_path)

