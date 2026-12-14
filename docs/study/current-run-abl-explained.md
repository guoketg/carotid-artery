# R50+DecoderCup 上「FGR-Cross split + ABL」：原理与结果

配套代码：[train.py](file:///e:/mkl/code/python_code/carotid-artery/train.py)、[trainer.py](file:///e:/mkl/code/python_code/carotid-artery/trainer.py)、[vit_seg_modeling.py](file:///e:/mkl/code/python_code/carotid-artery/networks/vit_seg_modeling.py)、[fgr.py](file:///e:/mkl/code/python_code/carotid-artery/networks/fgr.py)、[abl.py](file:///e:/mkl/code/python_code/carotid-artery/networks/abl.py)、[utils.py](file:///e:/mkl/code/python_code/carotid-artery/utils.py)；概念背景：[fgr-explained.md](fgr-explained.md)、[wavelet-input-routes.md](wavelet-input-routes.md)。

## 0. 一页版

2026-12-02 跑的命令（SPARC 先、Zhongnan 后，同一份代码；已收口）：

```powershell
train.py --dataset Carotid --list_dir ./lists/lists_official --recipe a0 --seed 42 `
  --batch_size 8 --grad_accum 1 --max_epochs 100 --eval_test_every 0 `
  --fgr 1 --fgr_pos dec --fgr_mode whole --fgr_cross 1 --fgr_band split `
  --arch baseline --vit_layers 0 --subset SPARC --abl 1
```

一句话：**R50+DecoderCup 的每个解码级输出先做一次「用 skip 的高频 + 本级低频」的通道门控改写（FGR-Cross split），再在 224² 输出特征上挂 8 方向头，只在当前预测边界像素上监督「朝 GT 边界走一步」（ABL）；主损失仍是 BCE+Dice。**

总损失（当前臂）：

```text
L = BCEWithLogits(out[:,1] − out[:,0], GT) + softDice
    + s(t) · 0.2 · CE_8(方向)          s(t) = min(1, epoch / 10)
```

结果：两库两臂均 exit 0。ABL 相对同格 split **没有正增量**：SPARC −0.31 Dice / +0.015 HD，Zhongnan −0.09 / −0.017，两库都未过「ΔDice ≥ +0.5 且 ΔHD ≤ −0.1」的门槛。**判定基准是同格 split 臂，不是 A0 基线**（这是用户对「split 之上加损失」的统一口径）。

参考读数（R50+DC，a0，seed 42，n=160/191；来自 results.md §17-B 与 §20）：

| 数据集 | 臂 | Dice (%) | ASSD | HD |
|---|---|---|---|---|
| SPARC | A0 基线 | 90.517 | 0.1439 | 0.6871 |
| SPARC | FGR-Cross split | 90.73 | 0.143 | 0.72 |
| SPARC | split + ABL | 90.416±3.77 | 0.147 | 0.736 |
| Zhongnan | A0 基线 | 91.734 | 0.1304 | 0.5600 |
| Zhongnan | FGR-Cross split | 92.35 | 0.120 | 0.52 |
| Zhongnan | split + ABL | 92.259±3.35 | 0.122 | 0.506 |

## 1. 输入是怎么处理的

原始数据是 Carotid2D 的 NIfTI 切片：读入后若为 3D 取中间层，标签二值化成 0/1。训练/验证/测试清单在 `lists/lists_official/<subset>/` 下按**病例**划分，SPARC 与 Zhongnan 各自独立，不能混训。

当前臂走 `--recipe a0`，数据链固定为：

1. `resize_a0_pair`：先 `scipy.ndimage.zoom(order=1)` 双线性缩放到 224²，再取 1%~99% 分位截断、min-max 拉到 [0,1]（[dataset_carotid.py#L91-L104](file:///e:/mkl/code/python_code/carotid-artery/datasets/dataset_carotid.py#L91-L104)）。
2. `augment_a0`（仅训练）：水平翻转 0.5、垂直翻转 0.2、仿射 0.4（±10°、±5%、±3%）、gamma 0.5（0.8~1.2）、轻对比度 0.25（[dataset_carotid.py#L107-L141](file:///e:/mkl/code/python_code/carotid-artery/datasets/dataset_carotid.py#L107-L141)）。
3. 输出 `image (1,224,224)`、`label (224,224)` long，训练 batch 为 8；进入网络前单通道复制成 3 通道给 R50（[vit_seg_modeling.py#L778-L782](file:///e:/mkl/code/python_code/carotid-artery/networks/vit_seg_modeling.py#L778-L782)）。

**消歧**：本模块里的「高频 hf」是对**特征图**做 4 邻域 Laplacian 幅值，不是输入侧老师定义的「对数域 Haar、LL 置零、IDWT 重建」的边缘图；后者只用于输入侧实验，当前臂没有输入侧小波分支。

## 2. 模型与损失

### 2.1 骨干与解码器

`--arch baseline --vit_layers 0` 是 R50 + DecoderCup，不是完整 TransUNet：ViT 段 0 层，等价于 R50 编码器直接接解码器。

| 阶段 | 运算 | 输出尺寸 |
|---|---|---|
| R50 编码 | ResNet50 + ImageNet21k 预训练 | 14²/1024 瓶颈 |
| 投影 | 1×1 patch embed 1024→768；ViT 0 层；`conv_more` 768→512 | 14²/512 |
| 解码 block0 | 上采样 2× + concat skip(28²/512) + 卷积 | 28²/256 |
| 解码 block1 | 上采样 2× + concat skip(56²/256) + 卷积 | 56²/128 |
| 解码 block2 | 上采样 2× + concat skip(112²/64) + 卷积 | 112²/64 |
| 解码 block3 | 上采样 2×，无 skip（`n_skip=3`） | 224²/16 |

解码通道表见 [vit_seg_configs.py#L52-L55](file:///e:/mkl/code/python_code/carotid-artery/networks/vit_seg_configs.py#L52-L55)；解码循环与模块挂载顺序见 [vit_seg_modeling.py#L450-L476](file:///e:/mkl/code/python_code/carotid-artery/networks/vit_seg_modeling.py#L450-L476)。

### 2.2 特征融合模块：FGR-Cross split

**融合位置**：解码器四级输出末端，排在解码 block 之后（本臂没挂 DDBE）、下一级上采样之前；四个接点分别在 28²/256、56²/128、112²/64、224²/16。R50 的第四级没有 skip（`n_skip=3`），所以 224² 那级退化为「用自己」的自门控，真正跨路的是前三级。

**三条信息的路**：

- 原特征 `x`：主干原样通过，参与残差和门控输入；
- 高频 `hf`：来自 **skip** 的 4 邻域 Laplacian 幅值，逐通道 z-score，再 2×2 均值池化到半分辨率并复制成三份（[wavelet.py#L56-L76](file:///e:/mkl/code/python_code/carotid-artery/networks/wavelet.py#L56-L76)）；
- 低频 `lf`：来自**本级解码特征 x** 的 Haar LL（不是上采样支；DecoderCup 的接线只把 skip 传给 FGR，见 [vit_seg_modeling.py#L668-L680](file:///e:/mkl/code/python_code/carotid-artery/networks/vit_seg_modeling.py#L668-L680)）。

**融合轴向**：通道轴 + 逐位置改写。门 `w` 是逐通道标量，对整张特征图广播；1×1 卷积只在每个像素内部混合通道，不做空间注意力、不看邻域。

**算子公式**（当前臂 `diff=False`）：

```text
hf = pool2x(zscore(|Δ²(skip)|))            # 三份
lf = HaarLL(x)
z_c = ⟨cat[x, hf, lf]_c, base_c⟩          # FcaNet 固定 DCT 多谱基
w = σ(Linear(3C → 2C))                     # 逐通道门
y = x + Conv1x1(2C → C)(w ⊙ cat[hf, lf])   # 残差改写
```

公式实现见 [fgr.py#L193-L216](file:///e:/mkl/code/python_code/carotid-artery/networks/fgr.py#L193-L216)；频带算子见 [lap.py#L11-L24](file:///e:/mkl/code/python_code/carotid-artery/networks/lap.py#L11-L24)。

**初始化与残差**：`gate.weight=0、gate.bias=2.0`，初始 `w=σ(2)≈0.88`（故意非零）；`fuse` 权重和偏置全零，所以第 0 步 `y≡x`，恒等起步。纪律是「一条链上只能有一个零」：唯一零点是 `fuse`，若 `gate` 也零初始化，`w⊙fuse` 两个零相乘会让模块永久关闭。

**通道对齐**：28² 级 skip 512→256、56² 级 256→128 各需一枚 1×1 `proj_s`；112² 级 64=64 恒等；224² 级无 skip。参数增量约 **+0.855M**（四级 gate/fuse 0.692M + 两级投影 0.164M），R50 宿主 20.22M → 约 21.08M（不含 ABL）。

**对照档位**（详见 [fgr-explained.md](fgr-explained.md)）：

| 对照 | 与当前 split 的差别 | 结论 |
|---|---|---|
| FGR 单源（lapf） | hf/lf 都取自本级 x，无 skip | R50 上增益接近噪声带 |
| FGR-Cross lapf | hf 取 skip，但只做全分辨率 Laplacian、无低频 | 保留的简化档 |
| FGRCrossV3 | 三源动态加权 + 空间对齐门 + 替代式融合 | R50 上三项均未过线 |
| DDBE | 文献重机器（SE/CBAM/转置卷积） | R50 上与 FGR 同级，本臂未挂 |

### 2.3 ABL（Active Boundary Loss，AAAI 2022）

**它解决什么问题**：BCE/Dice 对每个像素独立算误差，不告诉边界像素「该往哪个方向挪」；距离加权类损失（RHD、CVaR、Kervadec Boundary）只是在原位置把误差罚得更重，预测离 GT 很远时仍然没有明确方向。ABL 把「边界修正」变成一个分类问题：**在当前预测边界像素上，预测 8 邻域里哪一步能缩小到 GT 边界的距离**，用交叉熵监督。方向对了，下一步的预测边界就会整体向 GT 移动。

**为什么叫 Active**：监督像素集合不是固定的，而是每个 iteration 由当前预测的边界动态选出来——预测变、集合变，类似主动学习里「只挑当前最该纠正的样本」。

```text
具体例子：GT 边界是一条水平线，P 在它下方 5 px。
每个像素的 dg（到最近 GT 边界像素的距离）局部如下：

   4  4  4
   5  P  5       P 处 dg=5；上/左上/右上都是 4，下/左下/右下都是 6
   6  6  6

8 邻居里 dg 最小且 < 5 的是「上」，所以 P 处的 8 类标签 = 类 0（上）。
若 P 处 dg 已经是 0，或没有任何邻居更小，这个像素就不参与监督。
```

**“移动”是虚拟的**：ABL 在推理时不会真的平移任何像素，也不做后处理。它只是训练时在 P 处加一个 8 分类 CE，要求共享解码特征在 P 处编码出「朝哪个邻居走」的方向；方向学对后，下一次前向的主分割 logits 会在 P 附近重新分布，argmax 边界才**间接**向 GT 靠。也就是说：**标签是「移动方向」，实现是「方向分类损失」，效果是「主分割边界被间接拉动」**。并列时按 `_ABL_OFFSETS` 的顺序取第一个（上 → 下 → 左 → 右 → 左上 → 右上 → 左下 → 右下）。

**方向头**：输入解码器 224²/16 特征，`3×3 Conv 16→32 → GroupNorm(4) → ReLU → 1×1 Conv 32→8`，输出 8 个邻域方向的 logits；参数量 **+4,936**（[abl.py#L10-L21](file:///e:/mkl/code/python_code/carotid-artery/networks/abl.py#L10-L21)）。头**只在训练时用**，推理不参与、不改变主输出。

**选哪些像素监督**（[utils.py#L886-L921](file:///e:/mkl/code/python_code/carotid-artery/utils.py#L886-L921)）：

1. 对分割 logits 做 softmax 得 `p`，算每个像素与上下左右 4 邻居的 `KL(p_i‖p_j)`，取最大值，超过 `--abl_thr 0.1` 判为「预测边界像素」；
2. 由 GT 用 3×3 腐蚀取边界，再用欧氏距离变换得到每个像素到最近 GT 边界的距离 `dg`（[utils.py#L864-L883](file:///e:/mkl/code/python_code/carotid-artery/utils.py#L864-L883)）；
3. 在 8 个邻居里找 `dg` 最小的方向作为目标类；只有 `best_d < dg`（走一步确实更靠近 GT 边界）且 GT 非空的样本才计入。

**损失**：只在被选中的边界像素上对 8 类方向做交叉熵（[utils.py#L924-L940](file:///e:/mkl/code/python_code/carotid-artery/utils.py#L924-L940)），再乘预热权重：

```text
L_abl = CE_8(dir_logits[sel], target[sel])
L_total = L_main + s(t) · abl_w · L_abl,   abl_w=0.2, s(t)=min(1, epoch/10)
```

前 10 轮从 0 线性升到 0.2，因为训练早期预测边界本身不可靠。接入点在 [trainer.py#L950-L966](file:///e:/mkl/code/python_code/carotid-artery/trainer.py#L950-L966)，首步还会做一次「头参数/梯度/边界像素数」自检（[trainer.py#L1009-L1024](file:///e:/mkl/code/python_code/carotid-artery/trainer.py#L1009-L1024)）。

### 2.4 主损失与训练配置

主损失是 `bce_dice_sum`：`logit=out[:,1]−out[:,0]`，BCEWithLogits 与 soft Dice 各 1.0 相加（[trainer.py#L36-L54](file:///e:/mkl/code/python_code/carotid-artery/trainer.py#L36-L54)）。

`--recipe a0` 一次性点亮（[train.py#L602-L615](file:///e:/mkl/code/python_code/carotid-artery/train.py#L602-L615)）：

| 项 | 值 | 为什么 |
|---|---|---|
| 优化器 | AdamW，lr 1e-4，wd 0.01 | 与同组研究生 A0 口径一致 |
| 调度 | cosine 退火到 1e-6，按 iteration | 全项目共用，保证成对可比 |
| 梯度裁剪 | max_norm 1.0 | A0 口径 |
| batch | 真批 8，不累积 | A0 口径 |
| epoch | 100 | A0 口径 |
| 选模 | best-val（验证集逐 epoch Dice） | 测试前载入最好一轮 |
| seed | 42 | 单 seed 筛选；多 seed 需用户同意 |

训练循环、梯度累积、余弦调度与 NaN 守卫见 [trainer.py#L849-L1055](file:///e:/mkl/code/python_code/carotid-artery/trainer.py#L849-L1055)；best-val 选模与最终测试见 [trainer.py#L1125-L1157](file:///e:/mkl/code/python_code/carotid-artery/trainer.py#L1125-L1157)、[trainer.py#L1208-L1240](file:///e:/mkl/code/python_code/carotid-artery/trainer.py#L1208-L1240)。

## 3. 指标与结果

- **Dice**：`2|P∩G|/(|P|+|G|)`，越大越好；受阈值漂移影响。
- **ASSD**：预测表面与 GT 表面的平均对称距离（mm），越小越好。
- **HD**：medpy 的 `hd`，最大对称表面距离（mm），对离群点最敏感；项目只用 HD，不用 HD95（[metrics_carotid.py#L44-L51](file:///e:/mkl/code/python_code/carotid-artery/metrics_carotid.py#L44-L51)）。

评估流程：在 224 网格上 `argmax` 得 mask，再用最近邻重采样回**原始分辨率网格**，与原始 GT 比较；像素间距直接读 NIfTI 头，所以距离是 mm（[metrics_carotid.py#L69-L85](file:///e:/mkl/code/python_code/carotid-artery/metrics_carotid.py#L69-L85)）。

**怎么读**：

- ABL 是「split 之上加损失」，增量应对 **split 同格**算，而不是对 A0 基线；否则会把 split 本身的收益算到 ABL 头上。
- 判定门槛沿用项目规则：ΔDice ≥ +0.5 且 ΔHD ≤ −0.1 mm；单 seed 只作筛选。
- 注意 split 自己在 R50 上也只兑现了一部分：SPARC Dice +0.21 但 HD 反而 +0.03；Zhongnan +0.62 / −0.04。因此即使 ABL 相对 split 有正增量，也只能说明「在 split 之上的边际」，不能反推 split 在 R50 上已双过线。
- 噪声带约 ±0.3 Dice；小于这个量级的差值不应当作增益。
- **ABL 实测**：SPARC 90.416 / 0.147 / 0.736（对 split −0.31 / +0.015），Zhongnan 92.259 / 0.122 / 0.506（−0.09 / −0.017）；两库都不过门槛，ASSD/HD 基本不动。方向项没有改变边界误差的距离结构。

## 4. 代码实现在哪里

- 入口与参数：recipe [train.py#L602-L615](file:///e:/mkl/code/python_code/carotid-artery/train.py#L602-L615)、ABL 参数 [train.py#L531-L540](file:///e:/mkl/code/python_code/carotid-artery/train.py#L531-L540)、baseline 建模 [train.py#L1459-L1482](file:///e:/mkl/code/python_code/carotid-artery/train.py#L1459-L1482)。
- 数据：[CarotidDataset#L197-L289](file:///e:/mkl/code/python_code/carotid-artery/datasets/dataset_carotid.py#L197-L289)、A0 预处理 [L91-L141](file:///e:/mkl/code/python_code/carotid-artery/datasets/dataset_carotid.py#L91-L141)。
- 骨干/解码/挂载：[DecoderCup.forward#L428-L496](file:///e:/mkl/code/python_code/carotid-artery/networks/vit_seg_modeling.py#L428-L496)、FGR 挂载 [L668-L680](file:///e:/mkl/code/python_code/carotid-artery/networks/vit_seg_modeling.py#L668-L680)、ABL 头 [L751-L755](file:///e:/mkl/code/python_code/carotid-artery/networks/vit_seg_modeling.py#L751-L755)、前向返回 `'abl'` [L800-L811](file:///e:/mkl/code/python_code/carotid-artery/networks/vit_seg_modeling.py#L800-L811)。
- 模块：[FGRCross#L127-L228](file:///e:/mkl/code/python_code/carotid-artery/networks/fgr.py#L127-L228)、[ABLHead#L10-L21](file:///e:/mkl/code/python_code/carotid-artery/networks/abl.py#L10-L21)、[Laplacian#L11-L24](file:///e:/mkl/code/python_code/carotid-artery/networks/lap.py#L11-L24)。
- 损失与训练：[bce_dice_sum#L36-L54](file:///e:/mkl/code/python_code/carotid-artery/trainer.py#L36-L54)、ABL 损失接入 [L950-L966](file:///e:/mkl/code/python_code/carotid-artery/trainer.py#L950-L966)、方向目标 [utils.py#L886-L940](file:///e:/mkl/code/python_code/carotid-artery/utils.py#L886-L940)。
- 冒烟：[smoke_abl.py](file:///e:/mkl/code/python_code/carotid-artery/scripts/smoke_abl.py)。

## 5. 结论边界与其他

| 能说 | 不能说 |
|---|---|
| 本次验证的是 split+ABL，不是只加参数：`best_model.pth` 同时含 `abl_head.*` 与 `decoder.fgr_all.*` | ABL 在 R50+split 上有效——实测两库均未过门槛，SPARC 还掉 0.31 Dice |
| ABL 只在训练时作用于 224² 输出，推理不改变主输出 | ABL 能改善 HD——方向项只约束边界像素的移动方向 |
| split 是恒等起步，同 seed 基础权重与不挂载版逐位对齐 | split 在 R50 上已双过线——SPARC HD 实际 +0.03 |
| ABL 参数精确 +4,936，split 约 +0.855M | 换成 U-Net/TransUNet 也成立——ABL 目前只接 `--arch baseline` |

已知局限：

- ABL 的边界判据阈值 0.1、预热 10 轮是固定默认值，没有在 R50 上扫过；阈值偏大时监督像素很少，偏小时会把内部不确定区也算进来。
- GT 边界由 3×3 腐蚀得到，宽度约 1 px；8 邻域方向是整像素一步，没有亚像素。
- 当前臂单 seed 42，只能作筛选；按门槛未过，不补 317/1029。
- SPARC 的 −0.31 Dice 在噪声带边缘且方向为负，ZN 基本持平；两库都不支持「ABL 有效」。

复现命令（与队列清单 `scripts/manifests/abl_split_a0_20261202.csv` 一致）：

```powershell
E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe train.py `
  --dataset Carotid --list_dir ./lists/lists_official --recipe a0 --seed 42 `
  --batch_size 8 --grad_accum 1 --max_epochs 100 --eval_test_every 0 `
  --fgr 1 --fgr_pos dec --fgr_mode whole --fgr_cross 1 --fgr_band split `
  --arch baseline --vit_layers 0 --subset SPARC --abl 1
```
