"""CBAM-only 对照臂冒烟：恒等起步、梯度可达、四级参数量。

对解码器四级同形张量 (2, C, s, s)（256/28、128/56、64/112、16/224）逐级验证：
1) proj 零初始化时输出与输入逐位相同；
2) 一步反向传播后 proj 有非零梯度（CBAM 自身首步梯度为 0，proj 打开后恢复，
   与 DDBE 的 fuse 零初始化同型，不判死）；
3) 打印每级与合计参数量，供登记。
"""
import torch

from networks.ddbe import CBAMResidual

torch.manual_seed(1234)

LEVELS = ((256, 28), (128, 56), (64, 112), (16, 224))

total = 0
for ch, size in LEVELS:
    x = torch.randn(2, ch, size, size, requires_grad=True)
    mod = CBAMResidual(ch)
    y = mod(x)
    delta = (y - x).abs().max().item()
    n = sum(p.numel() for p in mod.parameters() if p.requires_grad)
    total += n
    y.sum().backward()
    grads = {k: (v.grad.abs().sum().item() if v.grad is not None else -1.0)
             for k, v in mod.named_parameters()}
    assert delta < 1e-6, f"CBAM@{ch}x{size} 初始化不是恒等"
    assert grads['proj.weight'] > 0, f"CBAM@{ch}x{size} proj 梯度为 0，模块会被冻死"
    zero_now = [k for k, g in grads.items() if g == 0.0]
    print(f"CBAM@{ch:>3}x{size:<3}: max|y-x|={delta:.3e} params={n/1e3:.1f}k "
          f"proj_grad={grads['proj.weight']:.3e} step0_zero_grad={zero_now}")
    x.grad = None

print(f"CBAM 四级合计: {total/1e6:.3f}M")
print("OK")
