"""lapf 档冒烟测试：FGR / FGRCross 的 band='lapf' 与旧 split 档并存。"""
import sys
sys.path.insert(0, '.')
import torch
from networks.fgr import FGR, FGRCross

x = torch.randn(2, 32, 28, 28)
m = FGR(32, 28, 28, band='lapf')
y = m(x)
print('FGR lapf out', tuple(y.shape), 'params', sum(p.numel() for p in m.parameters()),
      'identity_maxdiff', float((y - x).abs().max()))

c = FGRCross(32, 28, 28, band='lapf', skip_channels=32, require_skip=True)
y2 = c(x, skip=torch.randn(2, 32, 28, 28))
print('FGRCross lapf out', tuple(y2.shape), 'params', sum(p.numel() for p in c.parameters()),
      'identity_maxdiff', float((y2 - x).abs().max()))

c2 = FGRCross(128, 28, 28, band='lapf', skip_channels=256, require_skip=True)
print('FGRCross lapf proj out',
      tuple(c2(torch.randn(2, 128, 28, 28), skip=torch.randn(2, 256, 28, 28)).shape))

print('FGR split out', tuple(FGR(32, 28, 28)(x).shape))
print('FGRCross split out', tuple(FGRCross(32, 28, 28, require_skip=True)(
    x, skip=torch.randn(2, 32, 28, 28)).shape))

from networks.unet import UNet
for band in ('split', 'lapf'):
    net = UNet(in_channels=1, num_classes=2, fgr=True, fgr_pos='dec',
               fgr_cross=True, fgr_band=band)
    with torch.no_grad():
        o = net(torch.randn(1, 1, 224, 224))
    print('UNet fgr_cross band=%s out' % band,
          tuple(o[0].shape if isinstance(o, (tuple, list)) else o.shape),
          'params', sum(p.numel() for p in net.parameters()))
