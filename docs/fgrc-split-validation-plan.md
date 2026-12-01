# FGR-Cross split 验证与 Loss 改进计划

日期：2026-12-01  
范围：R50 + DecoderCup（R50DC）与 R50 + PlainUNet（U-Net）两宿主，SPARC / Zhongnan 两库，a0 协议。

## 0. 结论与主线

- 频率融合模块定为 **FGR-Cross split**，不再新增频带算子。
- 当前最大风险不是“再加模块”，而是 **split 的增益还没有被同接线、同容量的对照钉死**：
  - U-Net 上 split 对 baseline 是 +1.455 Dice / −0.116 HD（SPARC）、+1.263 / −0.163（ZN），过双门槛；
  - 但 split 的门是 3C→2C、fusion 是 2C→C，参数量明显大于 lapf（lapf 是 2C→C / C→C）；
  - 若 lapf 同接线也能拿到 +1.4，则涨点来自 Cross 接线或容量，不是 split 的池化频带。
- Loss 侧的事实：Boundary / RHD / CVaR / DDBE / FGR 的损失实验全部在 baseline 或其他模块上完成，**没有一条是在 split 之上做的**。所以下一步不是发明新损失，而是先验证 `split + 已验证损失` 是否可加。

## 1. 已有证据（a0，seed 42，100 ep，best-val）

### 1.1 中心内：split 对 baseline

| 宿主 | 数据集 | baseline Dice / ASSD / HD | split Dice / ASSD / HD | ΔDice | ΔHD |
|---|---|---|---|---|---|
| U-Net | SPARC | 88.831 / 0.17515 / 0.8494 | 90.286 / 0.14859 / 0.73329 | +1.455 | −0.116 |
| U-Net | Zhongnan | 90.472 / 0.15387 / 0.7223 | 91.735 / 0.12964 / 0.55918 | +1.263 | −0.163 |
| R50DC | SPARC | 90.517 / 0.14392 / 0.68709 | 90.792 / 0.14224 / 0.68361 | +0.275 | −0.003 |
| R50DC | Zhongnan | 91.734 / 0.13038 / 0.55998 | 92.238 / 0.12381 / 0.55921 | +0.504 | −0.001 |

注意：U-Net split 读数来自旧 split 实现的历史快照，**必须用恢复后的代码重跑确认**；R50 用 `_xfix` 快照（接线修复后的有效臂），不要用无 `_xfix` 的旧快照。

### 1.2 跨中心：split 对 baseline / DDBE-lap / FGR v1（今日推理）

同一批 a0、seed 42、epoch 99、同一 eval 脚本；split 用 `_xfix` 权重。

| 宿主 | 方向 | 配置 | Dice | ASSD | HD |
|---|---|---|---|---|---|
| R50DC | SPARC→ZN | baseline | 90.55 | 0.1487 | 0.6618 |
| R50DC | SPARC→ZN | DDBE-lap | 90.83 | 0.1450 | 0.6376 |
| R50DC | SPARC→ZN | FGR v1 | 90.97 | 0.1400 | 0.6263 |
| R50DC | SPARC→ZN | **split** | 90.69 | 0.1454 | 0.6500 |
| R50DC | ZN→SPARC | baseline | 87.35 | 0.2125 | 0.9552 |
| R50DC | ZN→SPARC | DDBE-lap | 87.36 | 0.2070 | 0.8815 |
| R50DC | ZN→SPARC | FGR v1 | 87.59 | 0.2166 | 1.0300 |
| R50DC | ZN→SPARC | **split** | 88.68 | 0.1860 | 0.8078 |
| U-Net | SPARC→ZN | baseline | 89.55 | 0.1656 | 0.7856 |
| U-Net | SPARC→ZN | DDBE-lap | 90.24 | 0.1520 | 0.7329 |
| U-Net | SPARC→ZN | FGR v1 | 91.04 | 0.1414 | 0.6249 |
| U-Net | SPARC→ZN | **split** | 90.98 | 0.1446 | 0.6518 |
| U-Net | ZN→SPARC | baseline | 84.85 | 0.2852 | 1.3047 |
| U-Net | ZN→SPARC | DDBE-lap | 86.85 | 0.2265 | 1.0878 |
| U-Net | ZN→SPARC | FGR v1 | 87.56 | 0.2076 | 0.9809 |
| U-Net | ZN→SPARC | **split** | 87.10 | 0.2202 | 1.0603 |

四格均值（仅供参考，不是正式统计）：

| 配置 | Dice | ASSD | HD |
|---|---|---|---|
| baseline | 88.075 | 0.2030 | 0.9268 |
| DDBE-lap | 88.82 | 0.1826 | 0.8350 |
| FGR v1 | 89.29 | 0.1764 | 0.8155 |
| **split** | **89.36** | **0.1741** | **0.7925** |

读法：

- **对 baseline：4/4 格 Dice 为正、HD 更低**；其中 3 格过双门槛（R50 ZN→SPARC +1.33 / −0.147；U-Net SPARC→ZN +1.43 / −0.134；U-Net ZN→SPARC +2.25 / −0.244），只有 R50 SPARC→ZN 是 +0.14 / −0.012，属于弱正。
- **对 FGR v1：四格均值 split 略好**（Dice 89.36 vs 89.29；HD 0.7925 vs 0.8155），但逐格是交换：R50 ZN→SPARC split 明显更好（+1.09 / −0.22），R50 SPARC→ZN 和 U-Net 两格略差。不能写成“split 全面优于 FGR”。
- **对 DDBE-lap：3/4 格 Dice 更好、3/4 格 HD 更低**，唯一例外是 R50 SPARC→ZN（split Dice −0.14、HD +0.012）。
- 结论：**“总体来说可以”成立**，split 是当前跨中心均值最好的配置，优势集中在较难的 ZN→SPARC 方向；但它是“均值更好 + 单格有交换”，不是一致提升。
- 按宿主拆开看：**R50 上 split 明显最好**（两向均值 Dice 89.69 / HD 0.729，FGR 为 89.28 / 0.828）；**U-Net 上 FGR v1 仍略好**（89.30 / 0.803 vs split 89.04 / 0.856）。若主线宿主是 U-Net，split 的定位应是“与 FGR 持平、优于 DDBE”，而不是“优于 FGR”。

## 2. 验证清单（门槛式，按顺序）

统一判据：**ΔDice ≥ +0.5 且 ΔHD ≤ −0.1** 才算过线；同方向两库一致才算通用，单库过线只记为“中心特异”。

### P0：先钉死 split 的归因（4 个训练臂）

1. **U-Net split × 2 库，用恢复后的代码重跑**  
   目的：确认历史 +1.45/+1.26 可复现。  
   快照后缀：`_fgrcsp`（Cross split，raw）。
2. **U-Net lapf × 2 库**（已在跑/排队）  
   目的：同接线、不同频带的控制。  
   判定：
   - split ≥ lapf + 0.5 Dice 且 HD 更低 → split 的池化频带有效；
   - split ≈ lapf → 涨点来自 Cross 接线/容量，频带不是原因；
   - split < lapf → 池化拖后腿，回到 lapf 或去掉 Cross。

### P1：排除容量与宿主（4 个训练臂）

3. **参数匹配的无 Cross 控制**：同参数量的 1×1/concat 改写，两库各一臂。  
   目的：若 P0 显示 split≈lapf 但两者都高于 baseline，用这个臂区分“Cross 接线”与“纯容量”。
4. **R50DC split × 2 库，用当前代码复核**：确认 R50 上仍只有 ±0.3，避免历史读数与当前实现不一致。

### P2：机制与外部有效性（按需）

5. **U-Net split raw vs diff**：R50 的 diff 在 ZN 有 HD −0.057、SPARC 反向；U-Net 只跑过 raw。  
   后缀：diff+split = `_fgrxsp`。
6. **best-HD vs best-Dice 选模核对**（零训练）：读现有 `metrics.csv`，看 U-Net split 的 HD 增益是否被 Dice 选模低估。
7. **受试者级划分 / 无切片泄漏复核**（零训练）：U-Net +1.4 会被审稿人重点查。
8. **跨中心 split 推理**：今日已完成 4 格，结果见 §1.2；待 U-Net split 重跑后再用新权重复核一次。

## 3. Loss 改进计划（只在 split 之上做）

### 3.1 组合验证（首选，2 臂）

把 U-Net 上已经过线的 **RHD sym + 边界带加权 CE** 直接叠到 split 上，两库各一臂。

- 为什么先做：这是唯一“零新公式、已有单独证据”的路径；如果可加，就是最稳的涨点。
- 理想结果：`split + RHD sym + boundary-band CE` 相对 split 再拿 ΔDice ≥ +0.5 / ΔHD ≤ −0.1，且两库同向。
- 如果叠上去反而掉：说明 split 的低通平滑已经吃掉了边界损失的收益，Loss 线冻结。

### 3.2 频率引导的边界损失（次选，2 臂）

用 split 自己的 `hf` / gate 响应构造空间权重 `w_b`（detach，按分位数归一化），只加权边界带 CE 或 edge loss，让损失跟随模块的高频先验，而不是固定距离图。

- 先检查 gate 在验证集上的边界命中率；命中率低则不做，避免 gate 噪声自我强化。
- 判据同上；只在一库过线记为探索性结果。

### 3.3 非对称侧向损失（备选，2 臂）

现有 Boundary / RHD / CVaR 都是对称的；误差审计是 39/40“稳定贴错侧”。用 signed distance 在内膜侧/外膜侧分别加权，或对“跨越真实边界的预测”加 margin，直接惩罚选错侧。

- 仍属距离族，但和已做的对称版本不是同一算子；只做一臂，不做剂量扫。

### 不做清单

Focal / Tversky / wIoU；再换距离变换；再加边缘分支；sched / 剂量扫；把 ±1px 带内忽略或软标签混进主表（只能作为“标注不确定性”单独实验，且同时报原始 GT）。

## 4. 理想结果与解释分支

- **理想**：U-Net split 复现 +1.4；split 相对 lapf ≥ +0.5；`split + RHD sym + 边界带 CE` 再可加、两库同向。此时主线成立，Loss 收工。
- **分支 A**：split≈lapf，但两者都高于 baseline → 故事改为“Cross 接线的跨路频带分工”，split 只是实现细节；补参数匹配对照。
- **分支 B**：split 复现但叠加损失无效 → 模块与损失冗余，论文写模块 + 跨中心 + 机制负结果，不再开损失。
- **分支 C**：U-Net split 复现失败（< +0.5）→ 主线回 R50 或改故事，停止在 split 上继续投入。

## 5. 代码、命令与口径

### 5.1 已恢复的代码

- `networks/wavelet.py`：恢复 `laplacian_split_channels`（4 邻域 Laplacian → abs → z-score → 2× 均值池化 → 三个相同细节槽；LL 仍为 Haar 低通）。
- `networks/fgr.py`：`FGR` / `FGRCross` 接受 `band='lapf'|'split'`；`FGRCross` 恢复 `diff`。
- `FGRCross` split 的门是 `3C→2C`、fusion `2C→C`，输入 `[x, hf, lf]`；`lf` 取解码支自身的 Haar LL（`LL(x)`），不是上采样支——与历史 checkpoint 的 gate 形状 `(2C, 3C)` 对齐。
- `networks/unet.py`、`networks/vit_seg_modeling.py`：传入 `fgr_cross_diff`。
- `eval_cross_center_a0.py`：新增 `--fgr_band`，历史 split 快照必须显式指定。

### 5.2 快照后缀

- Cross split（raw）：`_fgrcsp`
- Cross split（diff）：`_fgrxsp`
- FGR split：`_fgrsp`
- 不用无后缀的 `_fgrc` / `_fgr` 重跑，避免覆盖历史快照。

### 5.3 命令模板

训练（a0，其余参数沿用队列脚本）：

```
python train.py --subset SPARC --fgr 1 --fgr_pos dec --fgr_mode whole \
  --fgr_band split --fgr_cross 1 ...
```

跨中心推理：

```
python eval_cross_center_a0.py --ckpt <快照>\best_model.pth \
  --arch baseline --vit_layers 0 --fgr 1 --fgr_cross 1 --fgr_band split \
  --train_subset SPARC --test_subset Zhongnan ...
```

U-Net 用 `--arch unet --unet_style plain`；diff 加 `--fgr_cross_diff 1`。

### 5.4 口径提醒

- 恢复的 split 是“按文档 + 旧 FGR split 重建”的版本，`laplacian_split_channels` 原样来自删除前的 git；`lf=LL(x)` 由历史 checkpoint 的 gate 形状反推确认。旧实现未提交 git，若要与旧权重逐位对数，先做一次前向对照。
- R50 只用 `_xfix` 快照；无 `_xfix` 的是接线修复前的作废臂。
- 默认单 seed（1234）；多 seed 补跑需用户同意，统一用 42 / 317 / 1029。

## 6. 当前状态与下一步

- U-Net lapf 两臂在跑/排队（split 的关键控制）。
- 下一步：U-Net lapf 落盘后，先跑 U-Net split × 2 库重跑（`_fgrcsp`），再按 P0 判定进入 P1 或分支 A/B/C。
- Loss 组合臂等 P0 结论后再排，避免与 probe 抢卡。
