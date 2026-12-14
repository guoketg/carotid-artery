# coding=utf-8
"""ABL（Active Boundary Loss, AAAI 2022）的方向头。

只在训练时用：输入解码器 224² 输出特征，输出 8 邻域移动方向的 logits，
损失由 utils.active_boundary_loss 计算。推理不参与、不改变主输出。
"""
import torch.nn as nn


class ABLHead(nn.Module):
    def __init__(self, in_ch, hidden=32):
        super(ABLHead, self).__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 3, padding=1, bias=False),
            nn.GroupNorm(4, hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 8, 1),
        )

    def forward(self, x):
        return self.body(x)
