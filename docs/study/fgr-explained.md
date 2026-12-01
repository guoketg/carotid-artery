# FGR（频率门控改写器）：挂在解码器每一级，把频带支门控后残差改写回主链

配套代码：[fgr.py](file:///e:/mkl/code/python_code/carotid-artery/networks/fgr.py)；概念背景：[fusion-operators-explained.md](fusion-operators-explained.md)、[edge-fusion-explained.md](edge-fusion-explained.md)；位置与外接关系见 [module-suite-design.md](../module-suite-design.md) §10。

## 0. 一页版

FGR = Frequency-Gated Rewriter（频率门控改写器，2026-11-09 自研）。一句话：**在解码器每一级的输出点上，把该级特征拆成高/低两条频带支，用通道的 DCT 谱描述子算出逐通道门，门只调频带支，1×1 改写后残差加回原特征**。

```
y = x + Fuse1x1( σ(Linear(DCT描述子([x, hf, lf]))) ⊙ [hf, lf] )
```

位置必须先说清，这是最常被问错的地方：

- **只在解码器四级输出**（`--fgr_pos dec`，默认）。不是编码器内部，不是 skip 副本，不是注意力层里。
- 每级一个接点，**一共 4 个**；每级都排在 DDBE 之后（没挂 DDBE 时直接跟在 DBB 后）、下一级上采样之前，是该级链路的最后一步。
- 四级分辨率/通道（Plain U-Net）：28²/512 → 56²/256 → 112²/128 → 224²/64；R50+DecoderCup 解码通道为 256/128/64/16。

融合力度判定：层级上覆盖解码四级的浅中深，这一点不算弱；但**基础 FGR 是单源改写**——hf 和 lf 都从本级 `x` 自己身上拆，没有引入任何外部特征。所以它回答的是「频率内容怎么用」，不是「哪一路的信息该搬过来」。真正做跨路的是 FGR-Cross（hf 取编码器 skip、lf 取上采样支）。

最重要的数字（a0 配方，3 seed 合并）：U-Net 上 SPARC 基线 89.154±0.229 → FGR 90.136±0.112（+0.98 Dice，HD 0.848 → 0.748）；Zhongnan 90.582±0.180 → 91.745±0.018（+1.16，HD 0.712 → 0.559）。弱骨干上是全项目最强的单模块正信号；R50 强骨干上 FGR-Cross 只在 Zhongnan 兑现 Dice，HD 未到位。

## 1. 输入是怎么处理的

输入不是图像，是本级解码特征 `x (B, C, H, W)`。模块内把 `x` 拆成两条频带支，有**两档算子**（2026-12-01 起并存，`--fgr_band` 切换）：

| 档 | 高频 hf | 低频 lf | 代码 |
|---|---|---|---|
| `split`（历史默认） | 4 邻域 Laplacian 取幅值 → 逐样本 z-score → 2×2 均值池化到半分辨率 → 双线性插值回 H×W | Haar 低通 LL，上采样回 H×W | [wavelet.py#L295-L317](file:///e:/mkl/code/python_code/carotid-artery/networks/wavelet.py#L295-L317) |
| `lapf`（新口径，在测） | 同一套 Laplacian 幅值 + z-score，但**全分辨率直通**，不池化、不返回 LL | 无（门控与改写都只作用于 hf） | [wavelet.py#L280-L292](file:///e:/mkl/code/python_code/carotid-artery/networks/wavelet.py#L280-L292) |

`split` 档有一个容易写错的事实：`laplacian_split_channels` 返回的三个细节槽位是**同一幅幅值图复制三份**（`return ll, [d, d, d]`），前向 `d0+d1+d2` 等于 3×d，并不存在 Haar 的 |LH|+|HL|+|HH| 三个方向子带。这是当初为了和 4 子带小波接口对齐才凑的位数，不是为了方向信息。

**消歧**：这里的 hf/lf 是模块对**特征图**做的频带拆解，零参数、无第三方小波库；与输入侧老师定的「边缘图 / 小波高频图」不是一回事——后者是对**原始图像**做对数域 1 级 Haar、LL 置零、IDWT 重建、expm1 回原域（见 [wavelet-input-routes.md](wavelet-input-routes.md)）。

## 2. 模型与损失

### 2.1 挂载与单级数据流

| 步骤 | 运算 | 输出形状 | 作用 |
|---|---|---|---|
| 拆带 | `laplacian_split_channels(x)` 或 `laplacian_full_channels(x)` | hf、lf 各 (B,C,H,W) | 供给频带内容，零参数 |
| 谱描述子 | `z_c = ⟨cat[x,hf,lf]_c, base_c⟩` | z (B,3C)；lapf 档 (B,2C) | 每通道压成一个「频谱指纹」标量 |
| 门 | `w = σ(Linear(...))` | w (B,2C,1,1)；lapf 档 (B,C,1,1) | 逐通道标量开关，不看空间位置 |
| 改写 | `Fuse = Conv1x1(2C→C)`；lapf 档 C→C | (B,C,H,W) | 把门控后的频带支混回 C 通道 |
| 残差 | `y = x + Fuse(...)` | (B,C,H,W) | 同形输出，恒等起步 |

代码：[FGR.forward#L396-L421](file:///e:/mkl/code/python_code/carotid-artery/networks/fgr.py#L396-L421)；lapf 分支 [L397-L405](file:///e:/mkl/code/python_code/carotid-artery/networks/fgr.py#L397-L405)。

### 2.2 特征融合模块（最常被追问的部分）

- **融合位置**：解码器四级输出点，DDBE 之后。UNet 单级链路是 `ABF → concat(skip) → DBB → DDBE → FGR → 下一级`（[unet.py#L473-L492](file:///e:/mkl/code/python_code/carotid-artery/networks/unet.py#L473-L492)）；R50/TransUNet 是 `decoder_block → ddbe_all[i] → fem_dec[i] → fgr_all[i]`（[vit_seg_modeling.py#L490-L517](file:///e:/mkl/code/python_code/carotid-artery/networks/vit_seg_modeling.py#L490-L517)）。输入输出同形。
- **融合轴向**：**通道轴 + 逐位置改写**，不是空间轴注意力。1×1 卷积在每个像素位置内部混合通道；门 w 是逐通道标量，对整张特征图广播，完全不看邻域关系。三条信息的路：原图信息在 x 主干**原样通过**；高频/低频内容走频带支，被门调幅后改写回主干。
- **算子公式**：`z_c = ⟨cat[x,hf,lf]_c, base_c⟩`（FcaNet ICCV 2021 的固定多谱基，4×4 频率网格 16 个基循环分给各通道，`register_buffer(persistent=False)`，零参数不进 state_dict，[fgr.py#L37-L54](file:///e:/mkl/code/python_code/carotid-artery/networks/fgr.py#L37-L54)）；`w = σ(Linear(z))`；`y = x + Fuse1x1(w ⊙ [hf, lf])`，门只乘频带支，不乘主干。
- **初始化与残差**：`gate.weight=0`、`gate.bias=2.0` → 初始 w=σ(2)≈0.88 接近全开（故意非零）；`fuse` 权重与偏置全零 → 第 0 步输出逐位等于 x（恒等起步）。纪律是「一条链上只能有一个零」：唯一零点是 fuse。梯度走两条路——fuse 自身直连，gate 经 fuse 传导；若 gate 也零初始化，`w⊙fuse` 两个零相乘会让模块永久关闭。
- **参数增量**：`split` 档每级 gate 3C×2C + fuse 2C×C = 8C²+3C，UNet 四级 **+2.79M**（a0 的 Plain U-Net 28.95M→31.74M；旧 `--unet_style res` 版为 60.30M→63.09M）；R50 解码器通道小（256/128/64/16），四级 **+0.69M**（20.22M→20.91M）。`lapf` 档每级 2C²+C + C²+C = 3C²+2C，UNet 四级 **+1.05M**、R50 **+0.26M**，比 split 少 1.74M。
- **对照档位**：
  - vs DDBE（文献 BDFR-Net 模块，同挂解码器四级、同为改写式）：DDBE 是重机器（SE/CBAM/转置卷积三支拼接），FGR 是轻门控。R50 上 FGR 与 DDBE 同级。
  - vs ddbectl/plain：把 DDBE 三支换成普通特征增益≈噪声，FGR 反向检验「只有频带内容+轻门控」仍正——两对照夹逼出「增益来自频率内容本身，不是拼接结构」。
  - vs FGR-Cross：把 hf 改取 skip、lf 改取 up（[fgr.py#L195-L246](file:///e:/mkl/code/python_code/carotid-artery/networks/fgr.py#L195-L246)）。弱骨干上相对 FGR 边际几乎为零，R50 Zhongnan 上才看得出交叉互补。
  - vs FGRCrossV3：替代式三源门控（`x` 也作为材料参与，门 3C→3C + 对齐空间门 m，[fgr.py#L249-L343](file:///e:/mkl/code/python_code/carotid-artery/networks/fgr.py#L249-L343)）；只有 UNet/DecoderCup 宿主接，且与 `--fgr_cross` 互斥。
  - vs EFF：编码器侧跨尺度频带融合（lf 取更深一级），不是解码器位置，[fgr.py#L57-L124](file:///e:/mkl/code/python_code/carotid-artery/networks/fgr.py#L57-L124)。
- **其他位置档**（代码支持，当前主线未用）：`--fgr_pos enc` 挂编码器四级主链、改写后继续下采样（[unet.py#L451-L461](file:///e:/mkl/code/python_code/carotid-artery/networks/unet.py#L451-L461)），旧口径判负；`--fgr_pos skip` 只改 skip 副本（[unet.py#L518-L520](file:///e:/mkl/code/python_code/carotid-artery/networks/unet.py#L518-L520)），仅 UNet 宿主。

### 2.3 损失与训练配置

主损失为 2 通道 logits 的交叉熵 + Dice（a0 配方下为 BCE + Dice 各 1.0）。a0 统一协议：AdamW lr 1e-4、cosine 退火到 1e-6、wd 0.01、clip 1.0、真批 8 不累积、100 epoch、best-val 选模、seed 42（多 seed 补 317/1029）。选 a0 是因为全项目各臂共用同一配方，保证与基线成对可比，这是硬约束。旧口径（SGD 0.01 / 200 ep / bs4+ga2 / 0.5CE+0.5Dice）的数字只与那一代基线配对，不能与 a0 表混引。

## 3. 指标与结果

Dice=分割交并比（越大越好，受阈值漂移影响）；ASSD=表面平均对称距离（mm）；HD=medpy 口径 Hausdorff 距离（最大表面距离，越小越好，对离群点最敏感）。项目只用 HD，不使用 HD95。

三宿主读数（a0 配方；种子数标在表内，多种子为均值±标准差，单种子不给标准差）：

| 骨干 | 数据集 | 臂 | 种子 | Dice (%) | ASSD | HD |
|---|---|---|---|---|---|---|
| U-Net | SPARC | 基线 | 3 | 89.154±0.229 | 0.16883 | 0.84821 |
| U-Net | SPARC | FGR（单源） | 3 | 90.136±0.112 | 0.15126 | 0.74797 |
| U-Net | SPARC | FGR-Cross | 1 | 90.134 | 0.14986 | 0.70257 |
| U-Net | ZHONGNAN | 基线 | 3 | 90.582±0.180 | 0.15186 | 0.71225 |
| U-Net | ZHONGNAN | FGR（单源） | 3 | 91.745±0.018 | 0.12964 | 0.55879 |
| U-Net | ZHONGNAN | FGR-Cross | 1 | 91.816 | 0.12921 | 0.55133 |
| R50+DC | SPARC | 基线 | 3 | 90.342±0.124 | 0.14652 | 0.70686 |
| R50+DC | SPARC | FGR-Cross | 3 | 90.655±0.176 | 0.14333 | 0.68719 |
| R50+DC | ZHONGNAN | 基线 | 3 | 91.764±0.035 | 0.12988 | 0.55350 |
| R50+DC | ZHONGNAN | FGR-Cross | 3 | 92.303±0.066 | 0.12155 | 0.51347 |
| TransUNet | SPARC | 基线 | 1 | 90.809 | 0.13755 | 0.62218 |
| TransUNet | SPARC | FGR-Cross | 1 | 89.824 | 0.15661 | 0.70853 |
| TransUNet | ZHONGNAN | 基线 | 1 | 92.048 | 0.12610 | 0.51214 |
| TransUNet | ZHONGNAN | FGR-Cross | 1 | 92.408 | 0.11912 | 0.48535 |

R50+DC 的 Cross 行全部取 11-30 接线修复后的重跑目录；11-28 那批因 skip 从未传入、退化成自门控，已作废。U-Net 取 12-01 重跑的 r2u 目录，同因。

**怎么读**：

- **U-Net 上 FGR 单源是干净的正信号**：两个库都双指标过线（Dice +0.98 / +1.16，HD −0.10 / −0.15），3 seed 标准差小（±0.11、±0.02），不是噪声。
- **U-Net 上加 Cross 几乎不加分**：相对 FGR 单源，SPARC HD 只再降 0.045 且 Dice 反降 0.002；ZHONGNAN HD 降 0.007、Dice 涨 0.07。说明弱骨干上「把频率内容用起来」的收益已经被 FGR 吃满，跨路分工的边际接近零。
- **R50 上 FGR-Cross 兑现一半**：ZHONGNAN +0.54 Dice（过 0.5 门槛）、HD −0.040（未到 0.1 门槛）；SPARC +0.31 Dice、HD −0.020，两项都只到门槛的一半。方向可信、量级不够。
- **TransUNet 上 Cross 不成立**：SPARC 掉 0.99 点、ZHONGNAN 涨 0.36 点，方向相反，单 seed，不足以作结论。
- 噪声带约 ±0.3 Dice，任何小于这个量级的差值都不应当作增益。

**lapf 档（2026-12-01）**：已在 `split` 之外新增实现与 `--fgr_band` 开关，对照臂清单 `scripts/manifests/fgrlf_probe_20261201.csv`（8 臂：R50/U-Net × 两库 × {FGR lapf, FGR-Cross raw lapf}），**读数尚未落盘，此处不写数字**。淘汰规则：lapf 与 split 等价（|ΔDice|<0.5 且 |ΔHD|<0.1）则删 split、只留 lapf 为默认。

## 4. 代码实现在哪里

- 模块本体：[fgr.py](file:///e:/mkl/code/python_code/carotid-artery/networks/fgr.py)——DCT 基 [L37-L54](file:///e:/mkl/code/python_code/carotid-artery/networks/fgr.py#L37-L54)、EFF [L57-L124](file:///e:/mkl/code/python_code/carotid-artery/networks/fgr.py#L57-L124)、FGRCross [L127-L246](file:///e:/mkl/code/python_code/carotid-artery/networks/fgr.py#L127-L246)、FGRCrossV3 [L249-L343](file:///e:/mkl/code/python_code/carotid-artery/networks/fgr.py#L249-L343)、FGR [L346-L422](file:///e:/mkl/code/python_code/carotid-artery/networks/fgr.py#L346-L422)。
- 频带算子：[wavelet.py `laplacian_full_channels` L280-L292](file:///e:/mkl/code/python_code/carotid-artery/networks/wavelet.py#L280-L292)、[`laplacian_split_channels` L295-L317](file:///e:/mkl/code/python_code/carotid-artery/networks/wavelet.py#L295-L317)。
- UNet 挂载：[unet.py#L307-L347](file:///e:/mkl/code/python_code/carotid-artery/networks/unet.py#L307-L347)（`init_kaiming` 之后创建，同 seed 基础权重与不挂载版逐位一致）；解码串联 [_decode L473-L492](file:///e:/mkl/code/python_code/carotid-artery/networks/unet.py#L473-L492)。
- R50/TransUNet 挂载：[vit_seg_modeling.py#L706-L762](file:///e:/mkl/code/python_code/carotid-artery/networks/vit_seg_modeling.py#L706-L762)；前向 [L490-L517](file:///e:/mkl/code/python_code/carotid-artery/networks/vit_seg_modeling.py#L490-L517)。
- 开关与互斥校验：[train.py#L428-L463](file:///e:/mkl/code/python_code/carotid-artery/train.py#L428-L463)、[L689-L721](file:///e:/mkl/code/python_code/carotid-artery/train.py#L689-L721)。
- 冒烟：[test_fgr_lapf_20261201.py](file:///e:/mkl/code/python_code/carotid-artery/scripts/test_fgr_lapf_20261201.py)（lapf/split 两档形状与恒等起步）、[smoke_fgr_cross_wiring.py](file:///e:/mkl/code/python_code/carotid-artery/scripts/smoke_fgr_cross_wiring.py)（接线）、[smoke_fgr_v3.py](file:///e:/mkl/code/python_code/carotid-artery/scripts/smoke_fgr_v3.py)（v3）。

## 5. 结论边界与其他

| 能说 | 不能说 |
|---|---|
| 位置确定：解码器四级输出，DDBE 之后，每级一个接点共 4 个 | 它做的是多路深度特征融合——单源档两条频带都来自本级 x |
| 恒等起步成立，同 seed 基础权重与不挂载版逐位对齐 | 它在编码器内部起作用（`fgr_pos enc` 是另一档，且旧口径判负） |
| 弱骨干 U-Net 上 FGR 双指标过线、3 seed 稳定（+0.98~1.16 Dice） | R50 强骨干上基础 FGR 有效（+0.03 Dice，噪声带内） |
| R50 Zhongnan 上 FGR-Cross 的 Dice 过线（3 seed +0.54） | R50 上 Cross 的 HD 也过线（只降 0.040）；SPARC 两项都只到一半 |
| v3 在 ZHONGNAN 兑现（92.287 替代档），SPARC 三项全退 | v3 是通用改法——两库方向相反 |
| lapf 档已实现并有冒烟，等 8 臂读数 | lapf 比 split 更好或等价——还没跑，不许预判 |

已知局限：R50 上强骨干特征饱和，频带内容补不进空间（与「骨干强弱决定模块增益」的全局规律一致）；`split` 档 hf 三槽位共享同一幅幅值是有意简化的口径，方向信息依赖 x 主干自带；TransUNet 两档都是单 seed，只能作方向参考；所有跨库结论必须按库分别读，不能用一个库的结果覆盖另一个。

复现（PowerShell，弱骨干 FGR 单臂，a0 配方）：

```powershell
E:\mkl\code\python_code\carotid-artery\venv\Scripts\python.exe train.py --dataset Carotid --subset SPARC --recipe a0 --list_dir ./lists/lists_official --seed 42 --batch_size 8 --grad_accum 1 --max_epochs 100 --arch unet --unet_style plain --fgr 1
```

换成 lapf 档只加 `--fgr_band lapf`；跨路版在此基础上加 `--fgr_cross 1`。
