"""HD 尾部集中度诊断（2026-12-05）。

目的：在已有 split 基线的逐病例 metrics.csv 上，回答两个问题：
  1) 平均 HD 里有多少是由少数“尾部病例”贡献的？
  2) 如果只修复最差的 q% 病例（oracle），平均 HD 能降多少？

若 oracle 修复 top-10% 就能把均值拉低 > 0.1，则“选择性尾部修复（STR）”有明确上限；
否则任何尾部方法都不值得做。

用法：venv\\Scripts\\python.exe scripts/analyze_hd_tail.py
"""
import csv
import glob
import os

import numpy as np
from scipy.stats import spearmanr

MODEL_ROOT = r'E:\mkl\code\python_code\model\TU_Carotid224'

# 自动挑选 split 基线（3-seed 复核用的标签），排除叠加了其他损失的臂
KEYS = ('ms3_split', 'ms3_splitzn', 'ms3_splitunet', 'ms3_splitunetzn',
        'tu12split_sparc')


def load(run_dir):
    rows = []
    with open(os.path.join(run_dir, 'metrics.csv'), encoding='utf-8') as f:
        for r in csv.DictReader(f):
            rows.append({k: float(v) if k != 'case' else v for k, v in r.items()})
    return rows


def stats(rows, qs=(0.05, 0.10, 0.20)):
    hd = np.array([r['hd'] for r in rows], dtype=float)
    dice = np.array([r['dice'] for r in rows], dtype=float)
    cases = [r['case'] for r in rows]
    n = len(hd)
    order = np.argsort(-hd)
    all_sum = hd.sum()
    out = {
        'n': n,
        'mean_hd': hd.mean(),
        'mean_dice': dice.mean() * 100,
        'n_hd_gt1': int((hd > 1.0).sum()),
        'rho_dice_hd': float(spearmanr(dice, hd).statistic),
        'top10_cases': set(cases[i] for i in order[:max(1, int(round(n * 0.1)))]),
    }
    for q in qs:
        k = max(1, int(round(n * q)))
        top = order[:k]
        out['share_%d' % int(q * 100)] = float(hd[top].sum() / all_sum) * 100
        out['drop0_%d' % int(q * 100)] = float(hd[top].sum() / n)  # 修到完美
        out['dropmed_%d' % int(q * 100)] = float(
            (hd[top] - np.median(hd)).clip(min=0).sum() / n)  # 修到中位数
        # top-q 与 bottom-q Dice 的重叠：风险是否可由 Dice 发现
        bot = set(np.argsort(dice)[:k].tolist())
        out['ovl_%d' % int(q * 100)] = len(bot & set(top.tolist())) / k * 100
    return out


def short(name):
    parts = name.split('_')
    seed = next((p for p in parts if p.startswith('s') and p[1:].isdigit()), '?')
    subset = 'ZN' if 'Zhongnan' in name else ('SPARC' if 'SPARC' in name else '?')
    host = 'UNet' if ('splitunet' in name or 'punet' in name) else 'R50'
    return '%s/%s/%s' % (host, subset, seed)


def main():
    runs = []
    for p in glob.glob(os.path.join(MODEL_ROOT, '*', 'metrics.csv')):
        b = os.path.basename(os.path.dirname(p))
        if any(k in b for k in KEYS) and 'rhd' not in b and 'bures' not in b \
                and 'oldsplit' not in b:
            runs.append((short(b), p))

    rows = []
    for tag, p in sorted(runs):
        s = stats(load(os.path.dirname(p)))
        rows.append((tag, s))

    print('%-16s %3s %7s %7s %7s %7s %7s %7s %7s %6s' % (
        'run', 'n', 'HD', 'Dice', 'sh10', 'dr0_10', 'drM_10', 'dr0_20', 'ovl10', 'rho'))
    for tag, s in rows:
        print('%-16s %3d %7.3f %7.2f %6.1f%% %7.3f %7.3f %7.3f %6.1f%% %6.2f' % (
            tag, s['n'], s['mean_hd'], s['mean_dice'], s['share_10'],
            s['drop0_10'], s['dropmed_10'], s['drop0_20'], s['ovl_10'],
            s['rho_dice_hd']))

    if not rows:
        print('没有找到 split 基线 metrics.csv')
        return

    def agg(key):
        v = np.array([s[key] for _, s in rows], dtype=float)
        return v.mean(), v.std()

    print('\n汇总（%d 个 run，均值±sd）：' % len(rows))
    for key, name in [('share_5', 'top5% 占 HD 质量'), ('share_10', 'top10% 占 HD 质量'),
                      ('drop0_10', 'oracle 修 top10%（修到 0）'), ('dropmed_10', 'oracle 修 top10%（修到中位数）'),
                      ('drop0_20', 'oracle 修 top20%（修到 0）'), ('ovl_10', 'top10% HD 与 bottom10% Dice 重叠')]:
        m, sd = agg(key)
        unit = '%' if key.startswith(('share', 'ovl')) else ''
        print('  %-28s %6.2f%s ± %.2f' % (name, m, unit, sd))

    # 灾难病例是否跨 seed / 跨宿主稳定：稳定才说明风险头能学到
    from itertools import combinations
    groups = {}
    for tag, s in rows:
        host, subset, seed = tag.split('/')
        groups.setdefault((host, subset), []).append((seed, s['top10_cases']))
    print('\ntop10% 灾难病例一致性（随机重叠约 10%）：')
    all_ov = []
    for (host, subset), lst in sorted(groups.items()):
        if len(lst) < 2:
            continue
        ovs = []
        for (s1, a), (s2, b) in combinations(lst, 2):
            inter = len(a & b)
            ovs.append(inter / min(len(a), len(b)) * 100)
        all_ov += ovs
        print('  %-10s 跨 seed 重叠 %s' % ('%s/%s' % (host, subset),
                                         ' / '.join('%.0f%%' % v for v in ovs)))
    if all_ov:
        print('  跨 seed 平均重叠 %.0f%%' % (np.mean(all_ov)))

    # 跨宿主（R50 vs U-Net）同 subset/seed
    by = {}
    for tag, s in rows:
        host, subset, seed = tag.split('/')
        by[(subset, seed, host)] = s['top10_cases']
    cross = []
    for (subset, seed, host), a in by.items():
        other = 'UNet' if host == 'R50' else 'R50'
        b = by.get((subset, seed, other))
        if b:
            cross.append(len(a & b) / min(len(a), len(b)) * 100)
    if cross:
        print('  跨宿主平均重叠 %.0f%%' % np.mean(cross))


if __name__ == '__main__':
    main()
