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

分割网络为 ResNet-50（ImageNet-21k 预训练）与 DecoderCup，并在解码器每一级输出之后接入 FCCF 模块（1.1 节）。第一阶段采用 AdamW，学习率 $1\times10^{-4}$，权重衰减 0.01，余弦退火至 $1\times10^{-6}$，梯度裁剪 1.0，BCE 与 Dice 等权，训练 100 个 epoch，batch size 8，按验证集 Dice 选择模型。第二阶段仅改变学习率（$1\times10^{-5}$）、训练轮数（15）和 batch 设置（batch size 4、累积两步），其余设置不变。本文方法报告 3 次随机种子的均值，对比方法为单次训练结果。

### 2.2 数据预处理

实验使用两个颈动脉超声数据集 [6]。SPARC 含 510 张图像、144 名患者，按 280/70/160 划分为训练、验证与测试；Zhongnan 含 636 张图像、497 名患者，按 357/88/191 划分。两库均为颈动脉超声斑块图像，输入统一为 $224\times224$，标注为像素级斑块掩膜。

### 2.3 我们方法的性能

表 1 汇总 ResNet-50 骨干上的对比，表 2 汇总 U-Net 骨干上的对比。所有方法均在相同的训练设置下重新训练。BDFR-Net 使用 ResNet-50 + DecoderCup 实现；FDFUNet、XNet 与 GobletNet 使用 U-Net 实现，因此按骨干分表列出。

**表 1.** ResNet-50 骨干上的经典网络与频域方法对比。

| 方法 | SPARC DSC (%) | SPARC ASSD | SPARC HD | SPARC ΔArea (mm²) | Zhongnan DSC (%) | Zhongnan ASSD | Zhongnan HD | Zhongnan ΔArea (mm²) |
|---|---|---|---|---|---|---|---|---|
| ResNet-50 + DecoderCup [1,2] | 90.34 $\pm$ 0.15 | 0.147 $\pm$ 0.002 | 0.707 $\pm$ 0.025 | 1.93 $\pm$ 0.12 | 91.76 $\pm$ 0.04 | 0.130 $\pm$ 0.001 | 0.553 $\pm$ 0.006 | 1.42 $\pm$ 0.09 |
| DeepLabv3+ [8] | 89.06 $\pm$ 0.31 | 0.186 $\pm$ 0.019 | 1.016 $\pm$ 0.132 | 2.48 $\pm$ 0.49 | 90.89 $\pm$ 0.18 | 0.143 $\pm$ 0.004 | 0.624 $\pm$ 0.027 | 1.61 $\pm$ 0.06 |
| BDFR-Net [10] | 90.36 $\pm$ 0.08 | 0.147 $\pm$ 0.002 | 0.739 $\pm$ 0.041 | 2.18 $\pm$ 0.14 | 92.16 $\pm$ 0.13 | 0.122 $\pm$ 0.002 | 0.518 $\pm$ 0.018 | 1.41 $\pm$ 0.05 |
| **Ours** | **90.80 $\pm$ 0.09** | **0.140 $\pm$ 0.002** | **0.664 $\pm$ 0.035** | **1.86 $\pm$ 0.06** | **92.36 $\pm$ 0.04** | **0.119 $\pm$ 0.001** | **0.492 $\pm$ 0.015** | **1.40 $\pm$ 0.04** |

**表 2.** U-Net 骨干上的经典网络与频域方法对比。

| 方法 | SPARC DSC (%) | SPARC ASSD | SPARC HD | SPARC ΔArea (mm²) | Zhongnan DSC (%) | Zhongnan ASSD | Zhongnan HD | Zhongnan ΔArea (mm²) |
|---|---|---|---|---|---|---|---|---|
| U-Net [7] | 89.15 $\pm$ 0.28 | 0.169 $\pm$ 0.006 | 0.848 $\pm$ 0.017 | 2.63 $\pm$ 0.34 | 90.58 $\pm$ 0.22 | 0.152 $\pm$ 0.005 | 0.712 $\pm$ 0.029 | 1.80 $\pm$ 0.09 |
| U-Net++ [9] | 89.40 | 0.171 | 0.882 | 2.32 | 90.79 | 0.146 | 0.689 | 1.60 |
| XNet [12] | 89.56 $\pm$ 0.09 | 0.161 $\pm$ 0.002 | 0.819 $\pm$ 0.022 | 2.13 $\pm$ 0.16 | 90.97 $\pm$ 0.05 | 0.144 $\pm$ 0.001 | 0.675 $\pm$ 0.036 | 1.66 $\pm$ 0.02 |
| GobletNet [13] | 90.02 $\pm$ 0.16 | 0.154 $\pm$ 0.002 | 0.949 $\pm$ 0.146 | 2.00 $\pm$ 0.08 | 91.03 $\pm$ 0.10 | 0.143 $\pm$ 0.001 | 0.680 $\pm$ 0.025 | 1.69 $\pm$ 0.14 |
| FDFUNet [11] | 89.98 $\pm$ 0.06 | 0.154 $\pm$ 0.002 | 0.760 $\pm$ 0.017 | 2.06 $\pm$ 0.10 | 91.45 $\pm$ 0.12 | 0.135 $\pm$ 0.002 | 0.592 $\pm$ 0.003 | 1.53 $\pm$ 0.03 |
| **Ours** | **90.43 $\pm$ 0.18** | **0.147 $\pm$ 0.003** | **0.756 $\pm$ 0.043** | **1.97 $\pm$ 0.08** | **91.91 $\pm$ 0.13** | **0.128 $\pm$ 0.002** | **0.561 $\pm$ 0.023** | **1.51 $\pm$ 0.03** |

Ours 表示 FCCF 与分阶段微调的组合。在 ResNet-50 上，Ours 的 Dice、ASSD 与 HD 均优于 ResNet-50 + DecoderCup 与 DeepLabv3+；与 BDFR-Net 相比，Dice 接近（Zhongnan 上 92.36 对 92.16），ASSD 与 HD 更低。在 U-Net 上，Ours 的 Dice 最高，ASSD 与 HD 最低。表内方法除 U-Net++ 外均报告 3 次随机运行的均值 $\pm$ 标准差。

图 2 给出两种数据集上的定性对比。左三列为 SPARC、右三列为 Zhongnan，每列为一例；自上而下依次为原始图像、五种对比方法、Ours 与人工标注。可以看到，UNet、UNet++、XNet 等方法在斑块边缘容易出现外溢、断裂或多出的细长结构，而 Ours 的轮廓更贴合人工标注、边界更平滑，额外的碎片明显减少。

![图 2 两种数据集上的定性对比](figs/qual_compare.png)

表 1、表 2 只给出面积误差的均值，这里进一步考察算法测得的斑块面积与人工标注面积在病例级的一致性。图 3 与图 4 分别为 SPARC 与 Zhongnan 上的散点回归与 Bland–Altman 分析。

SPARC 上两者高度线性相关（$r=0.974$，$p<0.001$），回归斜率为 0.949、截距 1.15 mm²；Bland–Altman 平均偏差为 $+0.10$ mm²，95% 一致性界限为 $-5.43$ ~ $+5.63$ mm²。Zhongnan 上相关性更强（$r=0.983$），斜率 1.005、截距 0.07 mm²，平均偏差 $+0.17$ mm²，一致性界限 $-4.08$ ~ $+4.41$ mm²。两个数据集的平均偏差都接近零，说明算法整体上没有系统性高估或低估；SPARC 的一致性界限更宽，与其斑块面积分布更分散一致。

**表 3.** 斑块面积测量的一致性。

| 数据集 | Pearson $r$ | 回归拟合 | 平均偏差 (mm²) | 95% 一致性界限 (mm²) |
|---|---|---|---|---|
| SPARC | 0.974 | $y=0.949x+1.15$ | $+0.10$ | $-5.43$ ~ $+5.63$ |
| Zhongnan | 0.983 | $y=1.005x+0.07$ | $+0.17$ | $-4.08$ ~ $+4.41$ |

![图 3 SPARC 上的斑块面积一致性](figs/area_agree_sparc.png)

![图 4 Zhongnan 上的斑块面积一致性](figs/area_agree_zhongnan.png)

### 2.4 消融实验

表 4 给出 FCCF 与 Ours 的对比，并在 ResNet-50 与 U-Net 两种骨干上分别验证。在 ResNet-50 上，分阶段微调在两个数据集上均提高 Dice，并在 3 个随机种子上均降低 HD。SPARC 上 HD 平均下降 0.026 mm（$-3.8\%$），Zhongnan 上下降 0.020 mm（$-3.8\%$）；Dice 分别提高 0.19 和 0.16 个百分点；ASSD 亦同向下降。

**表 4.** 两种骨干上 FCCF 与 Ours 的对比（3 次运行的均值 $\pm$ 标准差）。

| 骨干 | 方法 | SPARC DSC (%) | SPARC ASSD | SPARC HD | SPARC ΔArea (mm²) | Zhongnan DSC (%) | Zhongnan ASSD | Zhongnan HD | Zhongnan ΔArea (mm²) |
|---|---|---|---|---|---|---|---|---|---|
| ResNet-50 | FCCF | 90.61 $\pm$ 0.09 | 0.144 $\pm$ 0.001 | 0.690 $\pm$ 0.026 | 1.95 $\pm$ 0.02 | 92.20 $\pm$ 0.12 | 0.122 $\pm$ 0.002 | 0.512 $\pm$ 0.008 | 1.40 $\pm$ 0.05 |
| ResNet-50 | **Ours** | **90.80 $\pm$ 0.08** | **0.140 $\pm$ 0.002** | **0.664 $\pm$ 0.029** | **1.86 $\pm$ 0.05** | **92.36 $\pm$ 0.03** | **0.120 $\pm$ 0.001** | **0.492 $\pm$ 0.012** | **1.40 $\pm$ 0.03** |
| U-Net | FCCF | 90.19 $\pm$ 0.19 | 0.152 $\pm$ 0.005 | 0.918 $\pm$ 0.328 | 2.06 $\pm$ 0.10 | 91.86 $\pm$ 0.10 | 0.128 $\pm$ 0.002 | 0.545 $\pm$ 0.004 | 1.52 $\pm$ 0.07 |
| U-Net | **Ours** | **90.43 $\pm$ 0.18** | **0.147 $\pm$ 0.003** | **0.756 $\pm$ 0.043** | **1.97 $\pm$ 0.08** | **91.91 $\pm$ 0.13** | **0.128 $\pm$ 0.002** | **0.561 $\pm$ 0.023** | **1.51 $\pm$ 0.03** |

> 注：U-Net 的 Ours 中，每个 seed 的 FCCF 与 15 epoch 微调一一对应；表中为 3 次运行的均值 ± 标准差。

跨骨干验证方面，为验证方法不只适用于 ResNet-50 骨干，本文将同样的两阶段调度用于标准 U-Net 骨干，结果同列于表 4。U-Net 上 Dice 提高 0.24/0.05 个百分点，ASSD 从 0.152 降至 0.147、从 0.128 降至 0.128；HD 均值变化为 SPARC $-0.162$ mm、Zhongnan $+0.016$ mm。需要说明，SPARC 的 HD 均值下降主要来自 s317 这个离群 seed 被修正（逐 seed 为 $-0.011/-0.493/+0.016$），Zhongnan 上 2/3 个 seed 的 HD 反而略升。因此 SFT 在 U-Net 上主要稳定 Dice，HD 的均值改善不能视为跨 seed 一致。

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
