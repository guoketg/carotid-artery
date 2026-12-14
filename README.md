# 颈动脉超声斑块分割：FGR-Cross Split + 分阶段微调

本仓库是颈动脉超声斑块分割的训练与评测代码。方法由两部分组成：

1. **FGR-Cross Split**：以 ResNet-50（ImageNet-21k 预训练）+ DecoderCup 为宿主，在解码器每一级输出之后接入频率融合模块。高频支取编码器 skip 特征，低频支取解码器当前级特征；两路经 Haar 拆分与跨支交互后融合回原特征，模块不改变解码器拓扑。
2. **分阶段微调（SFT）**：第一阶段按 A0 协议训练 100 epoch 收敛后，从最优 checkpoint 出发，用 15 epoch、学习率 $1\times10^{-5}$ 的 cosine 微调。数据、损失和 batch 配置与第一阶段一致，推理阶段不增加任何模块或开销。

## 环境

- Python 3.11.5（项目根目录 `venv`）
- PyTorch 2.x + CUDA，按本机 CUDA 版本安装：

```bash
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
```

预训练权重放在：

```text
../model/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz
```

数据根目录默认为 `E:\mkl\code\datasets\Carotid2D`，训练/测试划分在：

```text
lists/lists_official/SPARC
lists/lists_official/Zhongnan
```

## 训练

### 1. 第一阶段：FGR-Cross Split

```bash
python train.py --dataset Carotid --list_dir ./lists/lists_official \
  --recipe a0 --seed 42 --batch_size 8 --grad_accum 1 \
  --max_epochs 100 --eval_test_every 0 \
  --arch baseline --vit_layers 0 --subset SPARC \
  --fgr 1 --fgr_pos dec --fgr_mode whole --fgr_cross 1 --fgr_band split \
  --tag fgrc_split
```

### 2. 第二阶段：分阶段微调

把 `--init_ckpt` 指向第一阶段的最优权重：

```bash
python train.py --dataset Carotid --list_dir ./lists/lists_official \
  --recipe a0 --seed 42 --batch_size 4 --grad_accum 2 \
  --max_epochs 15 --eval_test_every 0 --base_lr 1e-5 \
  --arch baseline --vit_layers 0 --subset SPARC \
  --fgr 1 --fgr_pos dec --fgr_mode whole --fgr_cross 1 --fgr_band split \
  --init_ckpt /path/to/stage1/best_model.pth \
  --tag sft
```

### U-Net 骨干

将 `--arch baseline --vit_layers 0` 换成：

```bash
--arch unet --unet_style plain --unet_base 64
```

其余参数不变。

## 结果

3 个随机种子（42 / 317 / 1029）的均值：

| 骨干 | 数据集 | DSC (%) | ASSD (mm) | HD (mm) |
|---|---|---|---|---|
| ResNet-50 + DecoderCup | SPARC | 90.80 | 0.140 | 0.664 |
| ResNet-50 + DecoderCup | Zhongnan | 92.36 | 0.120 | 0.492 |
| U-Net | SPARC | 90.61 | 0.144 | 0.727 |
| U-Net | Zhongnan | 91.92 | 0.127 | 0.542 |

## 目录

```text
train.py                 # 训练入口（A0 协议、FGR-Cross、SFT）
test.py                  # 测试入口
networks/                # FGR-Cross、DecoderCup、U-Net 等网络
lists/lists_official/    # SPARC / Zhongnan 官方划分
scripts/                 # 实验队列与复现脚本
docs/paper/              # 方法与实验草稿
```

## 致谢

本仓库的骨干网络与数据加载代码基于 [TransUNet](https://github.com/Beckschen/TransUNet)（Chen et al.）。如果使用这部分代码，请同时引用原论文：

```bibtex
@article{chen2024transunet,
  title={TransUNet: Rethinking the U-Net architecture design for medical image segmentation through the lens of transformers},
  author={Chen, Jieneng and Mei, Jieru and Li, Xianhang and Lu, Yongyi and Yu, Qihang and Wei, Qingyue and Luo, Xiangde and Xie, Yutong and Adeli, Ehsan and Wang, Yan and others},
  journal={Medical Image Analysis},
  pages={103280},
  year={2024},
  publisher={Elsevier}
}
```
