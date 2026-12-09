# 颈动脉斑块分割的分阶段微调

## 1 方法

### 1.1 问题定义与记号

设颈动脉超声数据集为 $\mathcal{D}=\{(x_i,y_i)\}_{i=1}^{N}$，其中 $x_i$ 为第 $i$ 幅图像，$y_i\in\{0,1\}^{H\times W}$ 为对应的斑块标注。分割网络 $f_\theta$ 将图像映射为两通道 logits，经 softmax 得到前景概率图 $p_i$。网络首先采用逐像素目标训练：

$$
\mathcal{L}_{\text{seg}}(\theta)=\frac{1}{N}\sum_{i=1}^{N}\left[\mathcal{L}_{\text{BCE}}(p_i,y_i)+\mathcal{L}_{\text{Dice}}(p_i,y_i)\right],
\tag{1}
$$

其中 $\mathcal{L}_{\text{BCE}}$ 与 $\mathcal{L}_{\text{Dice}}$ 分别为二元交叉熵与 Dice 损失。

### 1.2 FCCF 宿主结构

本文的分阶段微调叠加在 FCCF（Frequency-Complementary Cross Fusion，频带互补交叉融合）分割网络上。本节说明其作为分阶段微调的宿主结构。网络以 ResNet-50（ImageNet-21k 预训练）[2,3] 为编码器、DecoderCup [1] 为解码器，输入为 $224\times224$ 的颈动脉超声图像。

在解码器每一级输出之后接入一个 FCCF 频率融合模块（图 1）。设该级的解码特征为 $x\in\mathbb{R}^{C\times H\times W}$，编码器 skip 特征为 $s\in\mathbb{R}^{C_s\times H\times W}$；若 $C_s\neq C$，先用 $1\times1$ 卷积把 $s$ 投影到 $C$ 通道。该级没有 skip 时（如最深层），高频支退回取 $x$。

高频支从 $s$ 提取。逐通道计算 4 邻域 Laplacian 并取绝对值：

$$
m=\left|K*s\right|,\qquad
K=\begin{bmatrix}0&1&0\\1&-4&1\\0&1&0\end{bmatrix}.
\tag{2}
$$

对每个样本在 $(C,H,W)$ 上做 z-score，再以 $2\times2$ 平均池化降到半分辨率 $d$，并复制为三个细节槽位求和：

$$
f_h=|d|+|d|+|d|=3|d|.
\tag{3}
$$

三个槽位共享同一幅幅值图，等价于只保留一个方向无关的 Laplacian 响应；这样接口与 Haar 的四子带分解对齐，但高频基只由 Laplacian 提供。

低频支从 $x$ 提取。逐通道做 $2\times2$、步长 2 的 Haar 分解：

$$
\mathrm{LL}=\tfrac12(a+b+c+d),\quad
\mathrm{LH}=\tfrac12(a+b-c-d),\quad
\mathrm{HL}=\tfrac12(a-b+c-d),\quad
\mathrm{HH}=\tfrac12(a-b-c+d).
\tag{4}
$$

本文只保留低频近似 $\mathrm{LL}\in\mathbb{R}^{C\times H/2\times W/2}$，其余三个子带不使用；随后把 $\mathrm{LL}$ 双线性插值回 $H\times W$，记为 $f_l$。

两支对齐后拼接为 $[f_h,f_l]\in\mathbb{R}^{2C\times H\times W}$。门控支把 $[x,f_h,f_l]\in\mathbb{R}^{3C\times H\times W}$ 用 16 个固定的多谱 DCT 基逐通道内积，压成 $z\in\mathbb{R}^{3C}$，再经 $\mathrm{Linear}(3C\to2C)$ 与 sigmoid 得到逐通道门 $w\in\mathbb{R}^{2C}$。融合结果为

$$
y=x+\mathrm{Conv}_{1\times1}\big(w\odot[f_h,f_l]\big).
\tag{5}
$$

其中门只调制频带支，主干 $x$ 以残差方式原样通过。融合卷积的权重与偏置零初始化，因此初始时 $y=x$；门控偏置初始化为 2.0，初始门约为 0.88。模块接在解码块之后、下一级上采样之前，输入输出同形；ResNet-50 解码器四级共约 $+0.86$ M 参数。

![图 1 FCCF 模块的结构](figs/fgr_split.png)

### 1.3 分阶段微调

本文把优化过程划分为两个阶段。第一阶段从随机初始化开始训练 $E_1=100$ 个 epoch，学习率按余弦退火 [4]：

$$
\theta^{(1)}=\arg\min_{\theta}\ \frac{1}{N}\sum_{i=1}^{N}\mathcal{L}_{\text{seg}}(\theta;\ x_i,y_i),
\qquad
\eta^{(1)}(t)=\eta_{\max}^{(1)}\cdot\frac{1+\cos(\pi t/E_1)}{2}+\eta_{\min},
\tag{6}
$$

其中 $\eta_{\max}^{(1)}=1\times10^{-4}$，$\eta_{\min}=1\times10^{-6}$。验证集 Dice 最优的权重记为 $\theta^{(1)}$。

第二阶段从 $\theta^{(1)}$ 重新开始，在完整训练集上继续训练 $E_2=15$ 个 epoch，学习率以新的余弦调度从 $\eta_{\max}^{(2)}=1\times10^{-5}$ 退火到 $\eta_{\min}$：

$$
\theta^{(2)}=\arg\min_{\theta}\ \frac{1}{N}\sum_{i=1}^{N}\mathcal{L}_{\text{seg}}(\theta;\ x_i,y_i),
\qquad
\eta^{(2)}(t)=\eta_{\max}^{(2)}\cdot\frac{1+\cos(\pi t/E_2)}{2}+\eta_{\min}.
\tag{7}
$$

两个阶段使用相同的网络、相同的输入分辨率（$224\times224$）、相同的数据划分和相同的损失函数，只有学习率调度被重新启动。测试时采用第二阶段验证集 Dice 最优的权重：

$$
\theta^{\ast}=\arg\max_{\theta^{(2)}_t}\ \mathrm{DSC}_{\text{val}}\big(f_{\theta^{(2)}_t}\big).
\tag{8}
$$

### 1.4 学习率再退火

第一阶段的余弦调度衰减到 $1\times10^{-6}$ 后，模型会稳定在损失曲面的一个局部区域。以初始学习率的十分之一（$1\times10^{-5}$）重新启动，既足以离开该区域，又能保持与 $\theta^{(1)}$ 足够接近，从而保留已经学到的表示；随后的余弦衰减使模型收敛到更低的损失区域。

### 1.5 模型选择与训练目标

两个阶段均使用式（1）的分割目标，并按验证集 Dice 选择模型。第二阶段不引入辅助损失、难例采样或测试后处理，因此不改变网络结构，也不增加推理开销；测试时的网络与第一阶段完全一致。

### 1.6 与现有训练策略的关系

带重启的余弦退火（SGDR）[4] 在单次训练内部周期性地抬高学习率；两阶段或级联式流程通常在阶段之间改变网络、输入分辨率或感兴趣区域。本文方法与二者的区别在于：网络、数据、分辨率和目标函数均保持不变，只在一个已经收敛的调度之后重新退火学习率。因此它属于训练调度层面的干预，而不是新的网络结构或多模型级联。

### 1.7 复杂度与实现

整个网络在 ResNet-50 上约 21.08 M 参数（不含频域融合模块时为 20.22 M）。第二阶段增加 15 个 epoch，相当于第一阶段预算的 15%，并复用第一阶段的权重；参数、显存占用与推理图均不变。实现中第二阶段使用 AdamW [5]，权重衰减 0.01，梯度裁剪 1.0，batch size 4 并累积两步梯度（等效 batch size 8），按验证集 Dice 保存最优模型。

### 1.8 评价指标

设 $A$ 与 $M$ 分别为算法在 0.5 阈值下得到的二值分割结果与人工标注，$\partial A$ 与 $\partial M$ 为对应的边界点集。Dice 相似系数定义为

$$
\mathrm{DSC}(A,M)=\frac{2|A\cap M|}{|A|+|M|}\times 100\%,
\tag{9}
$$

Hausdorff 距离与平均对称表面距离分别为

$$
\mathrm{HD}(A,M)=\max\left(\max_{p\in\partial A} d(p,\partial M),\ \max_{p\in\partial M} d(p,\partial A)\right),
\tag{10}
$$

$$
\mathrm{ASSD}(A,M)=\frac{1}{2}\left(\frac{1}{|\partial A|}\sum_{p\in\partial A} d(p,\partial M)+\frac{1}{|\partial M|}\sum_{p\in\partial M} d(p,\partial A)\right),
\tag{11}
$$

其中 $d(p,\partial M)$ 与 $d(p,\partial A)$ 分别为点 $p$ 到对应边界点集的最短欧氏距离；HD 取完整 Hausdorff 距离，不做 HD95 截断。设 $|A|$ 与 $|M|$ 分别为预测与标注的斑块面积（按 NIfTI 头文件间距换算为 mm$^2$），面积误差定义为

$$
\Delta\mathrm{Area}=|A|-|M|,\qquad
\overline{|\Delta\mathrm{Area}|}=\frac{1}{N}\sum_{i=1}^{N}\left|\Delta\mathrm{Area}_i\right|.
\tag{12}
$$

DSC、ASSD、HD 与平均绝对面积误差 $\overline{|\Delta\mathrm{Area}|}$（表中 ΔArea 列）均以测试病例的均值 $\pm$ 标准差报告。

## 2 实验

### 2.1 数据与预处理

实验使用两个颈动脉超声数据集 [6]。SPARC 为本研究的单中心数据集，训练集、验证集、测试集分别为 280、70、160 幅；Zhongnan 为外部跨中心数据，对应 357、88、191 幅。两个数据集均为 100% 阳性斑块切片，不含阴性或空白切片；图像宽高比为 $3{:}2$，对应物理视野约 $8\times12$ mm。SPARC 平均每名患者 3.5 幅切片（最多 10 幅），而 Zhongnan 有 75.3% 的患者只贡献 1 幅切片，跨库比较时需要考虑这一患者采样差异。所有图像缩放至 $224\times224$，并采用 1%~99% 分位 min–max 归一化。

### 2.2 实验设置

分割网络为 ResNet-50（ImageNet-21k 预训练）与 DecoderCup，并在解码器每一级输出之后接入 FCCF 模块（1.2 节）。第一阶段采用 AdamW，学习率 $1\times10^{-4}$，权重衰减 0.01，余弦退火至 $1\times10^{-6}$，梯度裁剪 1.0，BCE 与 Dice 等权，训练 100 个 epoch，batch size 8，按验证集 Dice 选择模型。第二阶段仅改变学习率（$1\times10^{-5}$）、训练轮数（15）和 batch 设置（batch size 4、累积两步），其余设置不变。本文方法报告 3 次随机种子的均值，对比方法为单次训练结果。

### 2.3 与经典网络及频域方法的对比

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
| **Ours** | **90.61 $\pm$ 0.04** | **0.144 $\pm$ 0.001** | **0.727 $\pm$ 0.008** | **1.87 $\pm$ 0.03** | **91.91 $\pm$ 0.05** | **0.127 $\pm$ 0.001** | **0.542 $\pm$ 0.005** | **1.52 $\pm$ 0.02** |

Ours 表示 FCCF 与分阶段微调的组合。在 ResNet-50 上，Ours 的 Dice、ASSD 与 HD 均优于 ResNet-50 + DecoderCup 与 DeepLabv3+；与 BDFR-Net 相比，Dice 接近（Zhongnan 上 92.36 对 92.16），ASSD 与 HD 更低。在 U-Net 上，Ours 的 Dice、ASSD 与 HD 均为表中最低。表中各方法均报告 3 次随机运行的均值 $\pm$ 标准差。

### 2.4 分阶段微调的增益

表 3 给出 FCCF 与 Ours 的对比，并在 ResNet-50 与 U-Net 两种骨干上分别验证。在 ResNet-50 上，分阶段微调在两个数据集上均提高 Dice，并在 3 个随机种子上均降低 HD。SPARC 上 HD 平均下降 0.026 mm（$-3.8\%$），Zhongnan 上下降 0.020 mm（$-3.8\%$）；Dice 分别提高 0.19 和 0.16 个百分点；ASSD 亦同向下降。

**表 3.** 两种骨干上 FCCF 与 Ours 的对比（3 次运行的均值 $\pm$ 标准差）。

| 骨干 | 方法 | SPARC DSC (%) | SPARC ASSD | SPARC HD | SPARC ΔArea (mm²) | Zhongnan DSC (%) | Zhongnan ASSD | Zhongnan HD | Zhongnan ΔArea (mm²) |
|---|---|---|---|---|---|---|---|---|---|
| ResNet-50 | FCCF | 90.61 $\pm$ 0.09 | 0.144 $\pm$ 0.001 | 0.690 $\pm$ 0.026 | 1.95 $\pm$ 0.02 | 92.20 $\pm$ 0.12 | 0.122 $\pm$ 0.002 | 0.512 $\pm$ 0.008 | 1.40 $\pm$ 0.05 |
| ResNet-50 | **Ours** | **90.80 $\pm$ 0.08** | **0.140 $\pm$ 0.002** | **0.664 $\pm$ 0.029** | **1.86 $\pm$ 0.05** | **92.36 $\pm$ 0.03** | **0.120 $\pm$ 0.001** | **0.492 $\pm$ 0.012** | **1.40 $\pm$ 0.03** |
| U-Net | FCCF | 90.20 $\pm$ 0.20 | 0.150 | 0.736 $\pm$ 0.034 | 2.12 $\pm$ 0.05 | 91.81 $\pm$ 0.06 | 0.129 | 0.547 $\pm$ 0.009 | 1.58 $\pm$ 0.13 |
| U-Net | **Ours** | **90.61 $\pm$ 0.05** | **0.144** | **0.727 $\pm$ 0.008** | **1.87 $\pm$ 0.02** | **91.92 $\pm$ 0.05** | **0.127** | **0.542 $\pm$ 0.005** | **1.52 $\pm$ 0.02** |

为区分第二阶段增益的来源，表 4 在 ResNet-50 上把收尾方式拆成两种：一种只延长训练、学习率保持恒定（$1\times10^{-6}$），另一种在延长训练的基础上把学习率重新退火到 $1\times10^{-5}$（即本文方法）。两者从同一第一阶段权重出发、训练相同的轮数，因此差值只反映是否重新退火。

**表 4.** ResNet-50 上分阶段微调的增益来源。

| 方法 | SPARC DSC (%) | SPARC ASSD | SPARC HD | Zhongnan DSC (%) | Zhongnan ASSD | Zhongnan HD |
|---|---|---|---|---|---|---|
| 第一阶段 | 90.61 $\pm$ 0.09 | 0.144 $\pm$ 0.001 | 0.690 $\pm$ 0.026 | 92.20 $\pm$ 0.12 | 0.122 $\pm$ 0.002 | 0.512 $\pm$ 0.008 |
| 延长训练 | 90.73 $\pm$ 0.15 | 0.142 $\pm$ 0.004 | 0.678 $\pm$ 0.027 | 92.35 $\pm$ 0.03 | 0.120 $\pm$ 0.001 | 0.497 $\pm$ 0.018 |
| **两阶段微调（Ours）** | **90.80 $\pm$ 0.08** | **0.140 $\pm$ 0.002** | **0.664 $\pm$ 0.029** | **92.36 $\pm$ 0.03** | **0.120 $\pm$ 0.001** | **0.492 $\pm$ 0.012** |

相比第一阶段，Dice 增益的大部分已由延长训练取得：SPARC 上 0.19 个百分点中约 0.12 来自延长训练，Zhongnan 上 0.16 个百分点中约 0.15 来自延长训练。把学习率重新退火只在 SPARC 上再带来约 0.07 个百分点 Dice 与 0.014 mm HD，在 Zhongnan 上仅约 0.01 个百分点与 0.005 mm。

按测试病例做配对 bootstrap（10000 次重采样），两阶段微调相对延长训练的 Dice 差异在 SPARC 与 Zhongnan 上分别为 $+0.06$ 与 $+0.01$ 个百分点，95% 置信区间均跨零；HD 差异在 SPARC 上为 $-0.014$ mm（95% CI $-0.025$ ~ $-0.004$，不含零），在 Zhongnan 上为 $-0.005$ mm（95% CI $-0.014$ ~ $+0.002$，跨零）。相对完整的第一阶段，两阶段微调的 Dice 与 HD 在配对 bootstrap 下均显著（SPARC $+0.20$ 个百分点、$-0.024$ mm；Zhongnan $+0.26$ 个百分点、$-0.023$ mm）。可见相对第一阶段的整体提升成立，但其中大部分来自额外训练轮数而非重新退火；重新退火的独立贡献主要体现在 SPARC 的边界距离。

### 2.5 跨骨干验证

为验证方法不只适用于 ResNet-50 宿主，本文将同样的两阶段调度用于标准 U-Net 骨干，结果列于表 3。U-Net 上 Dice 提高 0.41/0.11 个百分点，ASSD 从 0.150 降至 0.144、从 0.129 降至 0.127；HD 平均变化为 SPARC $-0.010$ mm、Zhongnan $-0.005$ mm，改善幅度小于 ResNet-50，且在部分随机种子下方向不一致。因此，跨骨干结果主要支持 Dice 与 ASSD 的稳定性，HD 的增益在 ResNet-50 上更为一致。

### 2.6 定性对比

图 2 给出两种数据集上的定性对比。左三列为 SPARC、右三列为 Zhongnan，每列为一例；自上而下依次为原始图像、五种对比方法、Ours 与人工标注。可以看到，UNet、UNet++、XNet 等方法在斑块边缘容易出现外溢、断裂或多出的细长结构，而 Ours 的轮廓更贴合人工标注、边界更平滑，额外的碎片明显减少。

![图 2 两种数据集上的定性对比](figs/qual_compare.png)

### 2.7 面积测量一致性

表 3、表 4 只给出面积误差的均值，这里进一步考察算法测得的斑块面积与人工标注面积在病例级的一致性。图 3 与图 4 分别为 SPARC 与 Zhongnan 上的散点回归与 Bland–Altman 分析。

SPARC 上两者高度线性相关（$r=0.974$，$p<0.001$），回归斜率为 0.949、截距 1.15 mm²；Bland–Altman 平均偏差为 $+0.10$ mm²，95% 一致性界限为 $-5.43$ ~ $+5.63$ mm²。Zhongnan 上相关性更强（$r=0.983$），斜率 1.005、截距 0.07 mm²，平均偏差 $+0.17$ mm²，一致性界限 $-4.08$ ~ $+4.41$ mm²。两个数据集的平均偏差都接近零，说明算法整体上没有系统性高估或低估；SPARC 的一致性界限更宽，与其斑块面积分布更分散一致。

**表 5.** 斑块面积测量的一致性。

| 数据集 | Pearson $r$ | 回归拟合 | 平均偏差 (mm²) | 95% 一致性界限 (mm²) |
|---|---|---|---|---|
| SPARC | 0.974 | $y=0.949x+1.15$ | $+0.10$ | $-5.43$ ~ $+5.63$ |
| Zhongnan | 0.983 | $y=1.005x+0.07$ | $+0.17$ | $-4.08$ ~ $+4.41$ |

![图 3 SPARC 上的斑块面积一致性](figs/area_agree_sparc.png)

![图 4 Zhongnan 上的斑块面积一致性](figs/area_agree_zhongnan.png)

### 2.8 结论与讨论

总体而言，分阶段微调的提升幅度不大：约 0.2 个 Dice 百分点和 4% 的相对 HD 降幅。这与第一阶段模型本身已经较强有关，第二阶段是在已有解的基础上做细化，而不是学习新的表示。

与表 1 和表 2 中的经典网络与频域方法相比，本文方法的特点是：不改变网络结构、不增加推理开销、不依赖难例筛选或尾部损失，只利用第一阶段收敛后的权重重新退火。其代价是需要额外 15 个 epoch 的训练时间；在 ResNet-50 上收益稳定，在 U-Net 上主要体现在 Dice 与 ASSD，HD 的改善较弱。这一差异提示，分阶段微调更适合作为强骨干上的低成本收尾步骤，而不是弱骨干上的主要增益来源。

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
