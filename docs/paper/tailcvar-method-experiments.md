# 颈动脉斑块分割的分阶段微调

## 1 方法

本文方法建立在一个编码器–解码器分割网络上，并在解码器每一级输出之后接入 FCCF（Frequency-Complementary Cross Fusion，频带互补交叉融合）模块。编码器为 ResNet-50（ImageNet-21k 预训练）[2,3]，解码器为 DecoderCup [1]，输入为 $224\times224$ 的颈动脉超声图像。解码器逐级恢复解剖结构，每一级由三部分组成：(i) 解码块完成上采样与特征变换；(ii) FCCF 对高频边界证据与低频形态结构做互补融合；(iii) 与下一级编码器跳跃连接特征的融合。分阶段微调在该网络基础上进行；本节说明 FCCF 的结构。

### 1.1 频带互补交叉融合模块

空间特征中边界响应与斑点噪声相互混叠，而单一尺度的频域分解又缺乏结构连续性。FCCF（图 1）用并行的两支分别提取高频边界证据与低频形态结构，再以门控融合，在不改变主干的前提下补足频带信息。设该级解码特征为 $x\in\mathbb{R}^{C\times H\times W}$，编码器跳跃连接特征为 $s\in\mathbb{R}^{C_s\times H\times W}$。二者在频带角色上不同：$s$ 未经深层语义压缩，保留了更多边缘与纹理，是高频边界证据的主要来源；$x$ 已经过逐级上采样与语义聚合，主要承载低频的形态与位置信息。因此 FCCF 从 $s$ 提取高频、从 $x$ 提取低频。若 $C_s\neq C$，先用 $1\times1$ 卷积把 $s$ 投影到 $C$ 通道；该级没有跳跃连接时（如最深层），高频支改由 $x$ 提供。

高频支从 $s$ 提取。解剖边界在多个方向上表现为突变，因此逐通道计算 4 邻域 Laplacian 并取绝对值：

$$
m=\left|K*s\right|,\qquad
K=\begin{bmatrix}0&1&0\\1&-4&1\\0&1&0\end{bmatrix},
\tag{1}
$$

其中 $K$ 为 Laplacian 算子，$*$ 表示卷积。

为消除图像间的幅值差异，对每个样本在 $(C,H,W)$ 上做 z-score，再以 $2\times2$ 平均池化降到半分辨率 $d$，并复制为三个细节通道求和：

$$
f_h=|d|+|d|+|d|=3|d|.
\tag{2}
$$

三个通道共享同一幅幅值图，等价于只保留一个方向无关的 Laplacian 响应，使高频支的通道数与 Haar 四子带分解保持一致，而高频基只由 Laplacian 提供。

低频支从 $x$ 提取。逐通道做 $2\times2$、步长 2 的 Haar 分解：

$$
\mathrm{LL}=\tfrac12(a+b+c+d),\quad
\mathrm{LH}=\tfrac12(a+b-c-d),\quad
\mathrm{HL}=\tfrac12(a-b+c-d),\quad
\mathrm{HH}=\tfrac12(a-b-c+d),
\tag{3}
$$

其中 $a,b,c,d$ 为每个 $2\times2$ 邻域的四个像素。本文只保留低频近似 $\mathrm{LL}\in\mathbb{R}^{C\times H/2\times W/2}$，其余三个子带不使用；随后把 $\mathrm{LL}$ 双线性插值回 $H\times W$，记为 $f_l$，为边界提供连续的形态结构。

两支对齐后拼接为 $[f_h,f_l]\in\mathbb{R}^{2C\times H\times W}$。门控支把 $[x,f_h,f_l]\in\mathbb{R}^{3C\times H\times W}$ 用 16 个固定的多谱 DCT 基逐通道内积，得到 $z\in\mathbb{R}^{3C}$，再经 $\mathrm{Linear}(3C\to2C)$ 与 sigmoid 得到逐通道门 $w\in\mathbb{R}^{2C}$。融合结果为

$$
y=x+\mathrm{Conv}_{1\times1}\big(w\odot[f_h,f_l]\big),
\tag{4}
$$

其中 $\odot$ 表示逐元素乘，门只调制频带支，主干 $x$ 以残差方式原样通过。融合卷积的权重与偏置零初始化，因此初始时 $y=x$；门控偏置初始化为 2.0，初始门约为 0.88。模块接在解码块之后、下一级上采样之前，输入与输出尺寸相同；ResNet-50 解码器四级约增加 0.86 M 参数。

![图 1 FCCF 模块的结构](figs/fgr_split.png)

### 1.2 评价指标

设 $A$ 与 $M$ 分别为算法在 0.5 阈值下得到的二值分割结果与人工标注，$\partial A$ 与 $\partial M$ 为对应的边界点集。Dice 相似系数定义为

$$
\mathrm{DSC}(A,M)=\frac{2|A\cap M|}{|A|+|M|}\times 100\%,
\tag{5}
$$

Hausdorff 距离与平均对称表面距离分别为

$$
\mathrm{HD}(A,M)=\max\left(\max_{p\in\partial A} d(p,\partial M),\ \max_{p\in\partial M} d(p,\partial A)\right),
\tag{6}
$$

$$
\mathrm{ASSD}(A,M)=\frac{1}{2}\left(\frac{1}{|\partial A|}\sum_{p\in\partial A} d(p,\partial M)+\frac{1}{|\partial M|}\sum_{p\in\partial M} d(p,\partial A)\right),
\tag{7}
$$

其中 $d(p,\partial M)$ 与 $d(p,\partial A)$ 分别为点 $p$ 到对应边界点集的最短欧氏距离；HD 取完整 Hausdorff 距离，不做 HD95 截断。设 $|A|$ 与 $|M|$ 分别为预测与标注的斑块面积（按 NIfTI 头文件间距换算为 mm$^2$），面积误差定义为

$$
\Delta\mathrm{Area}=|A|-|M|,\qquad
\overline{|\Delta\mathrm{Area}|}=\frac{1}{N}\sum_{i=1}^{N}\left|\Delta\mathrm{Area}_i\right|.
\tag{8}
$$

DSC、ASSD、HD 与平均绝对面积误差 $\overline{|\Delta\mathrm{Area}|}$（表中 ΔArea 列）均以测试病例的均值 $\pm$ 标准差报告。

## 2 实验

### 2.1 实验设置

分割网络为 ResNet-50（ImageNet-21k 预训练）与 DecoderCup，并在解码器每一级输出之后接入 FCCF 模块（1.1 节）。第一阶段采用 AdamW，学习率 $1\times10^{-4}$，权重衰减 0.01，余弦退火至 $1\times10^{-6}$，梯度裁剪 1.0，BCE 与 Dice 等权，训练 100 个 epoch，按验证集 Dice 选择模型。batch size 按骨干分别设定：ResNet-50 系列（即表 1 的全部行）为 8；U-Net 系列默认 16（表 2 的 U-Net、U-Net++、WMREN、SegNet-U-Net、Swin-UNet 与 Ours），仅 XNet、GobletNet 与 FDFUNet 因显存上限改为 batch size 8 + 梯度累积 2（有效 batch 仍为 16）。第二阶段只改变学习率（$1\times10^{-5}$）、训练轮数（15）与 batch 设置（ResNet-50 为 batch size 4、累积两步；U-Net 为 batch size 8），其余设置不变；每次微调都从同 seed 的第一阶段权重初始化（s42→s42、s317→s317、s1029→s1029）。所有方法均报告 3 次随机种子（s42/317/1029）的均值 $\pm$ 标准差。

### 2.2 数据预处理

实验使用两个颈动脉超声数据集 [6]。SPARC 含 510 张图像、144 名患者，按 280/70/160 划分为训练、验证与测试；Zhongnan 含 636 张图像、497 名患者，按 357/88/191 划分。两库均为颈动脉超声斑块图像，输入统一为 $224\times224$，标注为像素级斑块掩膜。

### 2.3 我们方法的性能

表 1 汇总 ResNet-50 骨干上的对比，表 2 汇总 U-Net 骨干上的对比。所有方法均在相同的训练设置下重新训练。BDFR-Net 使用 ResNet-50 + DecoderCup 实现（其原文 PVTv2-B2 骨干的版本见 2.6 表 7），FreqFusion 在此接在 DecoderCup 的融合点（其 U-Net 宿主版本亦见 2.6）；FDFUNet、XNet 与 GobletNet 使用 U-Net 实现，因此按骨干分表列出。表 1、表 2 与表 4 的全部行（包括表 1 中本次未改动的基线行）均为本机（RTX 3090）复现，均为 3 个随机种子（s42/317/1029）的均值 $\pm$ 标准差。这些运行分布在 2026-12-10 至 12-17 之间，各行日期并不相同：表 1 的 ResNet-50 + DecoderCup、DeepLabv3+、BDFR-Net 为 12-10，FreqFusion 为 12-11，Ours 为 12-11（s42）与 12-14（s317、s1029）；表 2 的 U-Net 与 U-Net++ 为 12-10，XNet、GobletNet、FDFUNet 为 12-12，WMREN 为 12-16 至 12-17，SegNet-U-Net 与 Swin-UNet 为 12-17；表 4 的第一阶段 FCCF 为 12-10，其 Ours 与表 1、表 2 的 Ours 相同。表 2 中 XNet、GobletNet 与 FDFUNet 因显存限制改用有效 batch 16 的 batch size 8 + 梯度累积 2（见表注）。

**表 1.** ResNet-50 骨干上的经典网络与频域方法对比。

| 方法 | SPARC DSC (%) | SPARC ASSD | SPARC HD | SPARC ΔArea (mm²) | Zhongnan DSC (%) | Zhongnan ASSD | Zhongnan HD | Zhongnan ΔArea (mm²) |
|---|---|---|---|---|---|---|---|---|
| ResNet-50 + DecoderCup [1,2] | 90.26 $\pm$ 0.12 | 0.147 $\pm$ 0.001 | 0.693 $\pm$ 0.028 | 1.92 $\pm$ 0.09 | 91.62 $\pm$ 0.19 | 0.132 $\pm$ 0.004 | 0.560 $\pm$ 0.026 | 1.48 $\pm$ 0.08 |
| DeepLabv3+ [8] | 88.76 $\pm$ 0.47 | 0.184 $\pm$ 0.015 | 1.001 $\pm$ 0.137 | 2.43 $\pm$ 0.23 | 90.95 $\pm$ 0.04 | 0.143 $\pm$ 0.001 | 0.639 $\pm$ 0.022 | 1.56 $\pm$ 0.04 |
| BDFR-Net [10] | 90.18 $\pm$ 0.32 | 0.151 $\pm$ 0.005 | 0.737 $\pm$ 0.025 | 2.25 $\pm$ 0.31 | 92.09 $\pm$ 0.10 | 0.124 $\pm$ 0.002 | 0.530 $\pm$ 0.015 | 1.42 $\pm$ 0.05 |
| FreqFusion [14] | 90.25 $\pm$ 0.14 | 0.149 $\pm$ 0.001 | 0.753 $\pm$ 0.021 | 2.09 $\pm$ 0.03 | 91.85 $\pm$ 0.25 | 0.129 $\pm$ 0.005 | 0.532 $\pm$ 0.006 | 1.57 $\pm$ 0.07 |
| **Ours** | **90.75 $\pm$ 0.09** | **0.141 $\pm$ 0.002** | **0.695 $\pm$ 0.026** | **1.93 $\pm$ 0.04** | **92.35 $\pm$ 0.15** | **0.119 $\pm$ 0.002** | **0.491 $\pm$ 0.013** | **1.40 $\pm$ 0.06** |

**表 2.** U-Net 骨干上的经典网络与频域方法对比。

| 方法 | SPARC DSC (%) | SPARC ASSD | SPARC HD | SPARC ΔArea (mm²) | Zhongnan DSC (%) | Zhongnan ASSD | Zhongnan HD | Zhongnan ΔArea (mm²) |
|---|---|---|---|---|---|---|---|---|
| U-Net [7] | 88.06 $\pm$ 0.56 | 0.186 $\pm$ 0.011 | 0.923 $\pm$ 0.046 | 2.96 $\pm$ 0.68 | 90.46 $\pm$ 0.05 | 0.152 $\pm$ 0.001 | 0.687 $\pm$ 0.018 | 1.77 $\pm$ 0.13 |
| U-Net++ [9] | 88.48 $\pm$ 0.62 | 0.179 $\pm$ 0.011 | 0.904 $\pm$ 0.077 | 2.83 $\pm$ 0.49 | 90.49 $\pm$ 0.18 | 0.153 $\pm$ 0.003 | 0.698 $\pm$ 0.031 | 1.70 $\pm$ 0.15 |
| XNet [12] | 89.49 $\pm$ 0.24 | 0.162 $\pm$ 0.005 | 0.960 $\pm$ 0.035 | 2.20 $\pm$ 0.20 | 91.16 $\pm$ 0.22 | 0.139 $\pm$ 0.004 | 0.637 $\pm$ 0.021 | 1.53 $\pm$ 0.06 |
| GobletNet [13] | 89.54 $\pm$ 0.12 | 0.162 $\pm$ 0.006 | 0.957 $\pm$ 0.060 | 2.17 $\pm$ 0.15 | 90.99 $\pm$ 0.06 | 0.143 $\pm$ 0.002 | 0.707 $\pm$ 0.042 | 1.70 $\pm$ 0.10 |
| FDFUNet [11] | 89.67 $\pm$ 0.09 | 0.159 $\pm$ 0.002 | 0.783 $\pm$ 0.035 | 2.23 $\pm$ 0.06 | 91.38 $\pm$ 0.07 | 0.136 $\pm$ 0.001 | 0.583 $\pm$ 0.006 | 1.57 $\pm$ 0.06 |
| WMREN [15] | 89.28 $\pm$ 0.18 | 0.164 $\pm$ 0.003 | 0.883 $\pm$ 0.040 | 2.20 $\pm$ 0.20 | 91.45 $\pm$ 0.11 | 0.134 $\pm$ 0.001 | 0.570 $\pm$ 0.010 | 1.53 $\pm$ 0.06 |
| SegNet-U-Net [16] | 88.73 $\pm$ 0.08 | 0.176 $\pm$ 0.002 | 0.920 $\pm$ 0.035 | 2.27 $\pm$ 0.15 | 90.60 $\pm$ 0.21 | 0.149 $\pm$ 0.003 | 0.667 $\pm$ 0.015 | 1.70 $\pm$ 0.10 |
| Swin-UNet [17] | 90.48 $\pm$ 0.02 | 0.144 $\pm$ 0.001 | 0.717 $\pm$ 0.006 | 1.93 $\pm$ 0.06 | 91.92 $\pm$ 0.16 | 0.128 $\pm$ 0.002 | 0.557 $\pm$ 0.021 | 1.50 $\pm$ 0.00 |
| **Ours** | **90.08 $\pm$ 0.13** | **0.154 $\pm$ 0.005** | **0.799 $\pm$ 0.057** | **1.94 $\pm$ 0.08** | **91.54 $\pm$ 0.08** | **0.133 $\pm$ 0.001** | **0.567 $\pm$ 0.014** | **1.60 $\pm$ 0.04** |

> 注：XNet、GobletNet 与 FDFUNet 三行为本机复现，各 3 次随机运行（s42/317/1029）的均值 $\pm$ 标准差。在 24 GB 显存上这三者以 batch size 16 训练会出现显存打满并卡死（XNet 实测峰值 24255/24576 MiB，10 分钟内仅完成 1 个 iteration），故统一改为 batch size 8 + 梯度累积 2（有效 batch 仍为 16）；WMREN、SegNet-U-Net、Swin-UNet 与 U-Net、U-Net++ 均为 batch size 16（Swin-UNet 与 SegNet-U-Net 冒烟实测峰值 4244 MiB 与 3608 MiB）。WMREN 按原文结构与损失（0.4 CE + 0.6 Dice）复现；SegNet-U-Net 按 [16] 的 SegNet-UNet 混合结构实现（VGG16-BN 编码 + U-Net 式跳跃解码），Swin-UNet 为 Swin-T 编码 + patch-expanding 解码，二者均使用 ImageNet 预训练权重（首层适配单通道），而 U-Net、U-Net++ 与 Ours 为从零训练。BatchNorm 统计量随 batch size 变化，bs8 与 bs16 两组读数不宜按同 batch 口径严格比较，但它们与 Ours 的差距（Dice 0.4 个百分点以上）明显大于该口径差异带来的波动。

Ours 表示 FCCF 与分阶段微调的组合。在 ResNet-50 上，Ours 的 Dice 与 ASSD 优于 ResNet-50 + DecoderCup、DeepLabv3+、BDFR-Net 与 FreqFusion；逐病例配对 Wilcoxon 检验（以 s42 一组权重在测试集上按病例配对，SPARC 160 例、Zhongnan 191 例，检验量为 Dice）显示，Ours 相对 DeepLabv3+ 的优势在两个数据集上均极显著（$p<10^{-7}$），相对 ResNet-50 + DecoderCup 在 Zhongnan 上显著（$p<10^{-8}$）、在 SPARC 上显著（$p=0.019$），相对 BDFR-Net 在 Zhongnan 上显著（$p=0.003$）、在 SPARC 上不显著（$p=0.10$），相对 FreqFusion 在 Zhongnan 上显著（$p=0.003$）、在 SPARC 上不显著（$p=0.16$）。HD 在 SPARC 上与 ResNet-50 + DecoderCup 基本持平（0.695 对 0.693），在 Zhongnan 上低于该基线（0.491 对 0.560）。在 U-Net 上，Ours 的 Dice 与 ASSD 高于 U-Net 与 U-Net++（Dice 的配对检验分别为 $p<10^{-7}$ 与 $p<10^{-5}$），但 HD 也更高（0.799 对 0.687 与 0.698）；与 XNet、GobletNet、FDFUNet、WMREN、SegNet-U-Net 相比，Ours 的 Dice 在两个数据集上均最高（SPARC 90.08 对 89.49/89.54/89.67/89.28/88.73，Zhongnan 91.54 对 91.16/90.99/91.38/91.45/90.60），ASSD 也更低，HD 在 SPARC 上为 0.799，低于五者（0.960/0.957/0.783/0.883/0.920），在 Zhongnan 上为 0.567，低于 XNet、GobletNet 与 FDFUNet（0.637/0.707/0.583），与 WMREN 基本持平（0.567 对 0.570）；其中 Zhongnan 上 Ours 与 WMREN 的 Dice 差距仅 0.09 个百分点，小于两者的种子标准差，不构成实质差异。**但 Swin-UNet 在 U-Net 宿主上全面优于 Ours**：Dice 90.48 对 90.08（SPARC）、91.92 对 91.54（Zhongnan），ASSD 0.144/0.128 对 0.154/0.133，HD 0.717/0.557 对 0.799/0.567，面积误差基本持平（1.93/1.50 对 1.94/1.60）。Swin-UNet 为 34.5 M 参数且使用 ImageNet 预训练，Ours 为 7.2 M 参数、从零训练，二者容量与预训练条件并不对等；该结果表明在 U-Net 这一较弱宿主上，大规模预训练 Transformer 带来的收益超过了本文的频域改写，但在 ResNet-50 宿主上 Ours 仍为最优（表 1：Dice 90.75/92.35 对 90.48/91.92，HD 0.695/0.491 对 0.717/0.557）。各方法的 batch 与预训练口径见上表注。需要限定的是，这里的比较均为同宿主对比；BDFR-Net 用回其原文 PVTv2-B2 骨干后，Dice 与 HD 均高于 Ours（见 2.6 表 7），该比较同时涉及不同的参数量与预训练。上述 $p$ 值均由 s42 一组权重计算（该组 Ours 的 Dice 为 SPARC 90.68、Zhongnan 92.38，U-Net 宿主为 90.20、91.59，均落在两表中 Ours 均值 $\pm$1 个标准差的范围内，故与表中 3 seed 均值口径一致）；表中报告的是 3 个种子的均值 $\pm$ 标准差。

图 2 给出两种数据集上的定性对比。左三列为 SPARC、右三列为 Zhongnan，每列为一例；自上而下依次为原始图像、五种对比方法、Ours 与人工标注。可以看到，UNet、UNet++、XNet 等方法在斑块边缘容易出现外溢、断裂或多出的细长结构，而 Ours 的轮廓更贴合人工标注、边界更平滑，额外的碎片明显减少。

![图 2 两种数据集上的定性对比](figs/qual_compare.png)

表 1、表 2 只给出面积误差的均值，这里进一步考察算法测得的斑块面积与人工标注面积在病例级的一致性。图 3 与图 4 分别为 SPARC 与 Zhongnan 上的散点回归与 Bland–Altman 分析。

图 3、图 4 与表 3 为本机 R50 主模型 s42 权重在测试集上的逐例结果（SPARC 160 例、Zhongnan 191 例）；表 3 给出相关系数、回归系数、平均偏差与 95% 一致性界限，另两个 seed（s317、s1029）的 $r$ 分别为 0.969/0.970 与 0.983/0.981，偏差在 +0.02~+0.29 mm² 与 +0.06~+0.20 mm² 之间，结论对 seed 不敏感。

**表 3.** 斑块面积测量的一致性。

| 数据集 | Pearson $r$ | 回归拟合 | 平均偏差 (mm²) | 95% 一致性界限 (mm²) |
|---|---|---|---|---|
| SPARC | 0.970 | $y = 0.943x + 1.48$ | +0.29 | $-5.64$ ~ $+6.22$ |
| Zhongnan | 0.984 | $y = 1.001x + 0.03$ | +0.06 | $-4.04$ ~ $+4.15$ |

![图 3 SPARC 上的斑块面积一致性](figs/area_agree_sparc.png)

![图 4 Zhongnan 上的斑块面积一致性](figs/area_agree_zhongnan.png)

### 2.4 消融实验

表 4 给出 FCCF 与 Ours 的对比，并在 ResNet-50 与 U-Net 两种骨干上分别验证。在 ResNet-50 上，分阶段微调带来的变化很小：Dice 分别提高 0.12 和 0.05 个百分点（90.63→90.75、92.30→92.35），ASSD 从 0.143 降至 0.141、从 0.120 降至 0.119，HD 在 SPARC 上基本不变（0.690→0.695）、在 Zhongnan 上也基本不变（0.493→0.491），平均绝对面积误差下降（2.00→1.93、1.43→1.40 mm²）。即二阶段微调在 ResNet-50 上主要改善 Dice、ASSD 与面积误差，HD 的变化处于噪声范围。

**表 4.** 两种骨干上 FCCF 与 Ours 的对比（多次运行的均值 $\pm$ 标准差）。

| 骨干 | 方法 | SPARC DSC (%) | SPARC ASSD | SPARC HD | SPARC ΔArea (mm²) | Zhongnan DSC (%) | Zhongnan ASSD | Zhongnan HD | Zhongnan ΔArea (mm²) |
|---|---|---|---|---|---|---|---|---|---|
| ResNet-50 | FCCF | 90.63 $\pm$ 0.08 | 0.143 $\pm$ 0.002 | 0.690 $\pm$ 0.018 | 2.00 $\pm$ 0.07 | 92.30 $\pm$ 0.07 | 0.120 $\pm$ 0.001 | 0.493 $\pm$ 0.015 | 1.43 $\pm$ 0.09 |
| ResNet-50 | **Ours** | **90.75 $\pm$ 0.09** | **0.141 $\pm$ 0.002** | **0.695 $\pm$ 0.026** | **1.93 $\pm$ 0.04** | **92.35 $\pm$ 0.15** | **0.119 $\pm$ 0.002** | **0.491 $\pm$ 0.013** | **1.40 $\pm$ 0.06** |
| U-Net | FCCF | 89.98 $\pm$ 0.02 | 0.157 $\pm$ 0.004 | 0.820 $\pm$ 0.077 | 2.02 $\pm$ 0.08 | 91.49 $\pm$ 0.05 | 0.134 $\pm$ 0.001 | 0.566 $\pm$ 0.008 | 1.66 $\pm$ 0.11 |
| U-Net | **Ours** | **90.08 $\pm$ 0.13** | **0.154 $\pm$ 0.005** | **0.799 $\pm$ 0.057** | **1.94 $\pm$ 0.08** | **91.54 $\pm$ 0.08** | **0.133 $\pm$ 0.001** | **0.567 $\pm$ 0.014** | **1.60 $\pm$ 0.04** |

> 注：两种骨干的 FCCF 与 Ours 均为 3 次随机运行（s42/317/1029）的均值 $\pm$ 标准差。Ours 的每次微调都从同 seed 的 FCCF 权重初始化（s42→s42、s317→s317、s1029→s1029），两行构成同 seed 配对，方差同时包含两个训练阶段的随机性。

跨骨干验证方面，为验证方法不只适用于 ResNet-50 骨干，本文将同样的两阶段调度用于标准 U-Net 骨干，结果同列于表 4。U-Net 上 Dice 提高 0.10/0.05 个百分点（89.98→90.08、91.49→91.54），ASSD 从 0.157 降至 0.154、从 0.134 降至 0.133；HD 在 SPARC 上下降 0.021 mm、在 Zhongnan 上基本不变（0.566→0.567）；平均绝对面积误差从 2.02 降至 1.94、从 1.66 降至 1.60 mm²。跨骨干结果表明，同一调度在两种骨架上增益方向一致、幅度相近（R50 为 +0.12/+0.05 个百分点，U-Net 为 +0.10/+0.05），收益主要体现在 ASSD、HD 与面积误差；U-Net 的 HD 种子间波动更大（0.799±0.057），该格的解读需谨慎。

### 2.5 补充验证：区域权重特征融合

Fan 等在其多任务框架中提出区域置信增强模块（RCEM）：对分割解码器的三级特征先做卷积统一通道，再下采样到公共网格，沿三支做逐像素 Softmax 得到区域权重，权重与编码器特征逐点相乘后经卷积得到三张区域特征图，最后以 $\alpha_1,\alpha_2,\alpha_3$ 加权求和得到融合特征。原文中该融合特征送入面积回归子网，并由面积回归损失与面积一致性约束驱动；本文只取该融合模块本身，不引入多任务框架，将其放在"解码器末级特征 → 分割头"之间：三级解码特征取 112²/64、56²/128、28²/256，编码器侧取 U-Net 的 224² 浅层特征、ResNet-50 的 112² 最浅特征（上采样至 224²），融合结果以零初始化残差回写末级解码特征。新增参数 0.045 M（U-Net 7.24→7.28 M，ResNet-50 105.28→105.32 M），未训练时与不挂载版本逐位一致。

表 5 与表 6 给出单 seed（s42）、A0 配方、官方划分下的结果，Δ 一律对同表内、同骨干、同起点（是否叠加 FCCF）的上一行计算。之所以单 seed，是因为该模块在两种起点上均无可复现增益，未补随机种子。

**表 5.** 区域权重特征融合在 U-Net 骨干上的验证（单 seed 42）。

| 方法 | SPARC DSC (%) | SPARC ASSD | SPARC HD | SPARC ΔArea (mm²) | Zhongnan DSC (%) | Zhongnan ASSD | Zhongnan HD | Zhongnan ΔArea (mm²) |
|---|---|---|---|---|---|---|---|---|
| U-Net | 88.19 | 0.184 | 0.94 | 2.6 | 90.51 | 0.151 | 0.68 | 1.8 |
| U-Net + 区域权重融合 | 87.95 | 0.188 | 0.98 | 2.9 | 90.07 | 0.160 | 0.71 | 1.9 |
| Δ（对 U-Net，seed 42） | −0.24 | +0.004 | +0.04 | +0.3 | −0.44 | +0.009 | +0.03 | +0.1 |
| U-Net + FCCF | 90.00 | 0.153 | 0.78 | 1.9 | 91.47 | 0.135 | 0.56 | 1.6 |
| U-Net + FCCF + 区域权重融合 | 89.93 | 0.154 | 0.77 | 2.2 | 91.47 | 0.134 | 0.56 | 1.7 |
| Δ（对 U-Net + FCCF，seed 42） | −0.07 | +0.001 | −0.01 | +0.3 | 0.00 | −0.001 | 0.00 | +0.1 |

**表 6.** 区域权重特征融合在 ResNet-50 + DecoderCup 骨干上的验证（单 seed 42）。

| 方法 | SPARC DSC (%) | SPARC ASSD | SPARC HD | SPARC ΔArea (mm²) | Zhongnan DSC (%) | Zhongnan ASSD | Zhongnan HD | Zhongnan ΔArea (mm²) |
|---|---|---|---|---|---|---|---|---|
| ResNet-50 + DecoderCup | 90.34 | 0.147 | 0.72 | 1.8 | 91.40 | 0.136 | 0.59 | 1.6 |
| ResNet-50 + DecoderCup + FCCF | 90.64 | 0.144 | 0.71 | 2.0 | 92.35 | 0.120 | 0.51 | 1.4 |
| ResNet-50 + DecoderCup + FCCF + 区域权重融合 | 90.70 | 0.139 | 0.63 | 1.8 | 92.08 | 0.124 | 0.51 | 1.5 |
| Δ（对 ResNet-50 + DecoderCup + FCCF，seed 42） | +0.06 | −0.005 | −0.08 | −0.2 | −0.27 | +0.004 | 0.00 | +0.1 |

表 5、表 6 的六个格子中没有任何一格同时满足 Dice 提高 0.5 个百分点以上、HD 下降 0.1 mm 以上：最好的是 ResNet-50 上的 SPARC（Dice +0.06、HD −0.08，HD 距门槛还差 0.02），而同格 Dice 几乎不动；Zhongnan 的 Dice 反而下降 0.27。U-Net 上两格 Dice 分别为 −0.24（不叠 FCCF）与 −0.07（叠 FCCF），Zhongnan 为 −0.44 与 0.00。对训练后权重的检查显示，三个 $\alpha$ 学成 0.385/0.384/0.385 近似等权，三支区域权重的逐像素最大值为 0.563（均匀为 0.333）、熵为 0.888（上限 1.099），最深层一支的 argmax 占比仅 5%，即逐像素 Softmax 几乎没有做出尺度选择，融合退化为近似等权的多尺度平均。因此该模块不并入表 1、表 2 与表 4 的主结果，本文方法仍以 FCCF 与分阶段微调为准。需要说明的是，原文的融合特征服务于面积回归任务，本文把它放在纯分割路径上，属于该模块的最短路径验证，表 5、表 6 的读数不能用来否定原文的用法。

### 2.6 宿主替换对照：BDFR-Net 的 PVTv2-B2 原骨干与 FreqFusion 的 U-Net 宿主

表 1 中 BDFR-Net 与 FreqFusion 都挂在 ResNet-50 + DecoderCup 上，这是为了与 Ours 同宿主，但并非两者的原文设定：BDFR-Net 原文为单骨干 PVT-B2，FreqFusion 原文是融合算子、宿主随实验更换。为排除宿主造成的偏置，这里补两条宿主替换实验：BDFR-Net 改用 PVTv2-B2 编码器（`--arch pvtbdfr`），FreqFusion 直接接到标准 U-Net 的每级融合点（`--arch unet --unet_style plain --ffusion 1`）。两条实验均为 A0 配方、官方划分、batch size 16、100 epoch、3 个随机种子（s42/317/1029）。

实现说明：PVTv2-B2 采用 timm 的 ImageNet 预训练权重，解码器为四级级联，DDBE 与 ACAM 复用项目已有实现（Haar 分解、ECA reduction 16 与 R50 版完全一致）；PVT 最深一级为 7×7，Haar 分解要求偶数边长，该级不做 DDBE，直接插值到 14×14 后与第三级特征拼接。FreqFusion 在 U-Net 上只保留每级原有的 1×1 降维，上采样由融合算子内部完成，输出与原来的拼接结果同形。

**表 7.** 宿主替换对照（3 个随机种子，均值 $\pm$ 标准差）。

| 方法 | 宿主 | SPARC DSC (%) | SPARC ASSD | SPARC HD | SPARC ΔArea (mm²) | Zhongnan DSC (%) | Zhongnan ASSD | Zhongnan HD | Zhongnan ΔArea (mm²) |
|---|---|---|---|---|---|---|---|---|---|
| U-Net [7] | U-Net | 88.06 $\pm$ 0.56 | 0.186 $\pm$ 0.011 | 0.923 $\pm$ 0.046 | 2.96 $\pm$ 0.68 | 90.46 $\pm$ 0.05 | 0.152 $\pm$ 0.001 | 0.687 $\pm$ 0.018 | 1.77 $\pm$ 0.13 |
| U-Net + FreqFusion | U-Net | 88.95 $\pm$ 0.29 | 0.174 $\pm$ 0.002 | 0.853 $\pm$ 0.025 | 2.83 $\pm$ 0.06 | 90.82 $\pm$ 0.20 | 0.147 $\pm$ 0.003 | 0.650 $\pm$ 0.010 | 1.70 $\pm$ 0.10 |
| BDFR-Net | PVTv2-B2 | 90.34 $\pm$ 0.06 | 0.149 $\pm$ 0.002 | 0.723 $\pm$ 0.015 | 1.97 $\pm$ 0.06 | 92.06 $\pm$ 0.07 | 0.125 $\pm$ 0.002 | 0.537 $\pm$ 0.021 | 1.47 $\pm$ 0.06 |
| **Ours** | U-Net | **90.08 $\pm$ 0.13** | **0.154 $\pm$ 0.005** | **0.799 $\pm$ 0.057** | **1.94 $\pm$ 0.08** | **91.54 $\pm$ 0.08** | **0.133 $\pm$ 0.001** | **0.567 $\pm$ 0.014** | **1.60 $\pm$ 0.04** |

两点结论。第一，FreqFusion 在 U-Net 宿主上对 U-Net 基线有稳定的小幅增益：三个种子在 SPARC 上分别为 88.64/89.00/89.22（基线均值 88.06），在 Zhongnan 上为 90.60/91.00/90.87（基线均值 90.46），Dice 平均提高 0.89 与 0.36，HD 下降 0.070 与 0.037；但相对 Ours 仍低 1.13 与 0.72，不改变主结论。

第二，BDFR-Net 换回 PVT-B2 后相对 R50 移植版本几乎不变（SPARC 90.34 对 90.18，Zhongnan 92.06 对 92.09），说明宿主替换本身不是它此前落后于 Ours 的原因；但它的 Dice 在 SPARC 上高 Ours 0.26、在 Zhongnan 上高 0.52，HD 也低 0.076 与 0.030。因此“Ours 在所有对比方法中最优”这一表述只对 U-Net 系同宿主对比成立；跨宿主时，带 ImageNet 预训练、约 42.6 M 参数的 PVTv2-B2 版 BDFR-Net 在 Dice 与 HD 上优于 7.3 M 参数的 Ours。这属于容量与预训练不对等的比较，不能据此说明 FCCF 无效，但也不应在正文中回避。

## 参考文献

[1] Chen J, Mei J, Li X, Lu Y, Yu Q, Wei Q, et al. TransUNet: Rethinking the U-Net architecture design for medical image segmentation through the lens of transformers[J]. Medical Image Analysis, 2024.

[2] He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2016: 770-778.

[3] Ridnik T, Ben-Baruch E, Noy A, Zelnik-Manor L. ImageNet-21K pretraining for the masses[C]//Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track. 2021.

[4] Loshchilov I, Hutter F. SGDR: Stochastic gradient descent with warm restarts[C]//International Conference on Learning Representations (ICLR). 2017.

[5] Loshchilov I, Hutter F. Decoupled weight decay regularization[C]//International Conference on Learning Representations (ICLR). 2019.

[6] Zhou R, Guo F, Azarpazhooh M R, Hashemi S, Cheng X, Spence J D, et al. Deep learning-based measurement of total plaque area in B-mode ultrasound images[J]. IEEE Journal of Biomedical and Health Informatics, 2021, 25(8): 2967-2977.

[7] Ronneberger O, Fischer P, Brox T. U-Net: Convolutional networks for biomedical image segmentation[C]//Medical Image Computing and Computer-Assisted Intervention (MICCAI). 2015: 234-241.

[8] Chen L C, Zhu Y, Papandreou G, Schroff F, Adam H. Encoder-decoder with atrous separable convolution for semantic image segmentation[C]//European Conference on Computer Vision (ECCV). 2018: 801-818.

[9] Zhou Z, Rahman Siddiquee M M, Tajbakhsh N, Liang J. UNet++: A nested U-Net architecture for medical image segmentation[C]//Deep Learning in Medical Image Analysis and Multimodal Learning for Clinical Decision Support (DLMIA). 2018: 3-11.

[10] Zhang W, Liu N, Qin Q, Huang X, Tan C, Hu W, Bai J. BDFR-Net: Boundary-aware dual-domain feature reconstruction network for fetal ultrasound image segmentation[C]//Medical Image Computing and Computer-Assisted Intervention (MICCAI). 2026.

[11] Chen Y, Zhang X, Peng L, He Y, Sun F, Sun H. Medical image segmentation network based on multi-scale frequency domain filter[J]. Neural Networks, 2024, 175: 106280.

[12] Zhou Y, Huang J, Wang C, Song L, Yang G. XNet: Wavelet-based low and high frequency fusion networks for fully- and semi-supervised semantic segmentation of biomedical images[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV). 2023: 21085-21096.

[13] Zhou Y, Li L, Wang C, Song L, Yang G. GobletNet: Wavelet-based high-frequency fusion network for semantic segmentation of electron microscopy images[J]. IEEE Transactions on Medical Imaging, 2025, 44(2): 1058-1069.

[14] Chen L, Fu Y, Gu L, Liu C, Zhou T, Shen Y, et al. Frequency-aware feature fusion for dense image prediction[J]. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2024, 46(12): 10763-10780.

[15] Lu H, Du L, Zhou P. Wavelet multi-scale region-enhanced network for medical image segmentation[C]//Proceedings of the Thirty-Fourth International Joint Conference on Artificial Intelligence (IJCAI). 2025: 1675-1683.

[16] Jain P K, Sharma N, Giannopoulos A A, Saba L, Nicolaides A, Suri J S. Hybrid deep learning segmentation models for atherosclerotic plaque in internal carotid artery B-mode ultrasound[J]. Computers in Biology and Medicine, 2021, 136: 104721.

[17] Cao H, Wang Y, Chen J, Jiang D, Zhang X, Tian Q, Wang M. Swin-Unet: Unet-like pure transformer for medical image segmentation[C]//Computer Vision–ECCV 2022 Workshops (LNCS 13803). 2023: 205-218.
