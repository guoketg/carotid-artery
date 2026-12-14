"""FGR-Cross split 单模块示意图（matplotlib 矢量绘制，无 SVG）。

风格对齐课题组论文插图：3D 特征块、虚线分组框、分支配色、算子圆圈、
衬线字体。只画模块本身，不画 backbone。

输出：
  docs/paper/figs/fgr_split.pdf   矢量，投稿用
  docs/paper/figs/fgr_split.png   400 dpi，文档预览
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import to_rgb
from matplotlib.patches import (Circle, FancyArrowPatch, FancyBboxPatch, Polygon,
                                Rectangle)

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'axes.linewidth': 0,
})

ORANGE = '#E9A06B'
GREEN = '#7FB3A8'
PURPLE = '#B9A7D6'
BLUE = '#94A9C4'
INK = '#2B2B2B'
GREY = '#6B6B6B'


def mix(c, f, to_white=True):
    r, g, b = to_rgb(c)
    t = 1.0 if to_white else 0.0
    return (r + (t - r) * f, g + (t - g) * f, b + (t - b) * f)


def edge(c):
    return mix(c, 0.55, to_white=False)


def slab(ax, x, y, w, h, color, sym=None, dx=1.05, dy=0.85):
    e = edge(color)
    ax.add_patch(Polygon([(x, y + h), (x + dx, y + h + dy),
                          (x + w + dx, y + h + dy), (x + w, y + h)],
                         closed=True, facecolor=mix(color, 0.55),
                         edgecolor=e, lw=0.9, zorder=3))
    ax.add_patch(Polygon([(x + w, y), (x + w + dx, y + dy),
                          (x + w + dx, y + h + dy), (x + w, y + h)],
                         closed=True, facecolor=mix(color, 0.22, to_white=False),
                         edgecolor=e, lw=0.9, zorder=3))
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor=e,
                           lw=1.0, zorder=4))
    if sym:
        ax.text(x + w / 2, y + h / 2, sym, ha='center', va='center',
                color='white', fontsize=9.3, fontweight='bold', zorder=5)


def box(ax, x, y, w, h, title, sub=None, fc='white', ec=INK, fs=8.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle='round,pad=0.10,rounding_size=0.42',
                                facecolor=fc, edgecolor=ec, lw=1.0, zorder=4))
    if sub:
        ax.text(x + w / 2, y + h * 0.64, title, ha='center', va='center',
                fontsize=fs, color=INK, zorder=5)
        ax.text(x + w / 2, y + h * 0.30, sub, ha='center', va='center',
                fontsize=fs - 0.8, color=INK, zorder=5)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha='center', va='center',
                fontsize=fs, color=INK, zorder=5)


def group(ax, x0, y0, x1, y1, title, color, title_align='left'):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle='round,pad=0.0,rounding_size=0.8',
                                facecolor='none', edgecolor=color,
                                lw=0.9, linestyle=(0, (4, 3)), zorder=1))
    if title_align == 'left':
        ax.text(x0 + 0.7, y1 - 0.7, title, ha='left', va='top',
                fontsize=8.4, fontweight='bold',
                color=mix(color, 0.15, to_white=False), zorder=6)
    else:
        ax.text(x1 - 0.7, y1 - 0.7, title, ha='right', va='top',
                fontsize=8.4, fontweight='bold',
                color=mix(color, 0.15, to_white=False), zorder=6)


def arrow(ax, pts, color, lw=1.1, ms=8.5, bridge_idx=None, z=3):
    for i in range(len(pts) - 2):
        line, = ax.plot([pts[i][0], pts[i + 1][0]],
                        [pts[i][1], pts[i + 1][1]],
                        color=color, lw=lw, zorder=z, solid_capstyle='round')
        if bridge_idx is not None and i == bridge_idx:
            line.set_path_effects([pe.withStroke(linewidth=lw + 2.4,
                                                 foreground='white')])
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle='-|>',
                                 mutation_scale=ms, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, zorder=z + 1))


def operator(ax, x, y, sym, r=1.55):
    ax.add_patch(Circle((x, y), r, facecolor='white', edgecolor='#3A3A3A',
                        lw=1.1, zorder=5))
    ax.text(x, y, sym, ha='center', va='center', fontsize=12.5,
            color=INK, zorder=6)


def junction(ax, x, y, color):
    ax.add_patch(Circle((x, y), 0.30, facecolor=color, edgecolor='white',
                        lw=0.8, zorder=6))


# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(figsize=(7.6, 4.56))
ax.set_xlim(0, 100)
ax.set_ylim(0, 60)
ax.set_aspect('equal')
ax.axis('off')

group(ax, 3, 3, 97, 56, '', '#8A8A8A')
ax.text(5, 58.0, 'FGR-Cross Split', ha='left', va='center',
        fontsize=10.5, fontweight='bold', color=INK)

# 输入
slab(ax, 6, 47, 4.5, 4.2, ORANGE, r'$s$')
slab(ax, 6, 30, 4.5, 4.2, GREEN, r'$x$')

# 高频支
group(ax, 13, 45.5, 43, 55, r'High-frequency (skip $s$)', ORANGE)
box(ax, 17, 45.8, 9.5, 4.4, 'Laplacian', r'$|\nabla^2 s|$')
slab(ax, 33, 45.4, 4.5, 4.4, ORANGE, r'$f_h$')
arrow(ax, [(11.6, 49.0), (17.0, 49.0)], mix(ORANGE, 0.35, to_white=False))
arrow(ax, [(26.5, 47.8), (33.0, 47.8)], mix(ORANGE, 0.35, to_white=False))

# 低频支
group(ax, 13, 27.5, 43, 37, r'Low-frequency (decoder $x$)', GREEN)
box(ax, 17, 27.9, 9.5, 4.4, 'Haar DWT', 'LL only')
slab(ax, 33, 27.5, 4.5, 4.4, GREEN, r'$f_l$')
arrow(ax, [(11.6, 30.1), (17.0, 30.1)], mix(GREEN, 0.35, to_white=False))
arrow(ax, [(26.5, 29.8), (33.0, 29.8)], mix(GREEN, 0.35, to_white=False))

# 融合区
group(ax, 45, 35, 94, 50, 'Fusion', BLUE, title_align='right')
box(ax, 48, 38.0, 10, 7.0, 'Concat', r'$[f_h,\,f_l]$')
box(ax, 61, 38.0, 7, 7.0, 'Conv', r'$1\times1$')
operator(ax, 71, 41.5, r'$\otimes$')
operator(ax, 79, 41.5, r'$\oplus$')
slab(ax, 86, 39.2, 4.5, 4.4, BLUE, r'$y$')

arrow(ax, [(38.7, 47.6), (53.0, 47.6), (53.0, 45.0)],
      mix(ORANGE, 0.35, to_white=False))
arrow(ax, [(38.7, 29.8), (53.0, 29.8), (53.0, 38.0)],
      mix(GREEN, 0.35, to_white=False))

arrow(ax, [(58.0, 41.5), (61.0, 41.5)], INK)
arrow(ax, [(68.0, 41.5), (69.45, 41.5)], INK)
arrow(ax, [(72.55, 41.5), (77.45, 41.5)], INK)
arrow(ax, [(80.55, 41.5), (86.0, 41.5)], INK)

# 门控
group(ax, 45, 11, 77, 27, '', PURPLE)
ax.text(46.0, 11.5, 'Frequency-aware gate', ha='left', va='bottom',
        fontsize=8.4, fontweight='bold',
        color=mix(PURPLE, 0.15, to_white=False), zorder=6)
box(ax, 51, 14.5, 11, 6.6, 'DCT + FC', r'$\sigma$', fs=8.4)
arrow(ax, [(62.0, 17.8), (71.0, 17.8), (71.0, 39.95)],
      mix(PURPLE, 0.15, to_white=False))
ax.text(71.9, 29.5, r'$w$', ha='left', va='center', fontsize=9.5,
        color=mix(PURPLE, 0.2, to_white=False), zorder=6)

# 三条门控输入
junction(ax, 8.25, 30.0, mix(GREEN, 0.35, to_white=False))
arrow(ax, [(8.25, 30.0), (8.25, 15.8), (51.0, 15.8)],
      mix(GREEN, 0.35, to_white=False))

junction(ax, 44.0, 47.6, mix(ORANGE, 0.35, to_white=False))
arrow(ax, [(44.0, 47.6), (44.0, 19.6), (51.0, 19.6)],
      mix(ORANGE, 0.35, to_white=False), bridge_idx=0)

junction(ax, 47.0, 29.8, mix(GREEN, 0.35, to_white=False))
arrow(ax, [(47.0, 29.8), (47.0, 17.6), (51.0, 17.6)],
      mix(GREEN, 0.35, to_white=False), bridge_idx=0)

# 残差 x -> 加法（走最下方，避开所有竖线）
arrow(ax, [(10.5, 30.0), (10.5, 7.5), (79.0, 7.5), (79.0, 39.95)],
      mix(GREEN, 0.35, to_white=False))
ax.text(54.0, 8.2, r'$x$', ha='left', va='center', fontsize=9.0,
        color=mix(GREEN, 0.3, to_white=False), zorder=6)

# 图例
ax.plot([8, 12], [4.6, 4.6], color=INK, lw=1.1, solid_capstyle='round')
ax.add_patch(FancyArrowPatch((12, 4.6), (13.2, 4.6), arrowstyle='-|>',
                             mutation_scale=8, color=INK, lw=1.1))
ax.text(14.0, 4.6, 'feature flow', va='center', fontsize=7.4, color=INK)

ax.add_patch(Circle((35.0, 4.6), 1.0, facecolor='white', edgecolor='#3A3A3A', lw=1.0))
ax.text(35.0, 4.6, r'$\otimes$', ha='center', va='center', fontsize=8.0)
ax.text(36.8, 4.6, 'channel gate', va='center', fontsize=7.4, color=INK)

ax.add_patch(Circle((58.0, 4.6), 1.0, facecolor='white', edgecolor='#3A3A3A', lw=1.0))
ax.text(58.0, 4.6, r'$\oplus$', ha='center', va='center', fontsize=8.0)
ax.text(59.8, 4.6, 'residual add', va='center', fontsize=7.4, color=INK)

ax.text(96.5, 4.6, r'one module per decoder level ($\times 4$)',
        ha='right', va='center', fontsize=7.2, color=GREY)

out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   'docs', 'paper', 'figs')
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, 'fgr_split.pdf'), bbox_inches='tight', pad_inches=0.04)
fig.savefig(os.path.join(out, 'fgr_split.png'), dpi=400, bbox_inches='tight', pad_inches=0.04)
print('saved', os.path.join(out, 'fgr_split.pdf'))
