"""从 --eval_ckpt 生成的 taft_select_<subset>.csv 构造 TAFT 训练列表。

规则（与 2026-12-06 之前的 TAFT 设计一致）：
  难例 = 训练集 HD 最高的 top q（默认 10%），每条重复 --dup 次；
  回放 = 其余病例中随机 --replay（默认 20%），每条 1 次；
  val/test 原样复制官方列表。

用法：
  python scripts/make_taft_lists.py --subset Zhongnan \
      --csv logs/queue/taft_select_Zhongnan.csv \
      --out lists/lists_taft_zn_r50dc
"""
import argparse
import csv
import os
import random


def norm(p):
    p = p.replace('\\', '/')
    while p.startswith('./'):
        p = p[2:]
    return p


def read_list(path):
    with open(path, encoding='utf-8') as f:
        return [ln.strip() for ln in f if ln.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subset', required=True)
    ap.add_argument('--csv', required=True)
    ap.add_argument('--base_dir', default='./lists/lists_official')
    ap.add_argument('--out', required=True)
    ap.add_argument('--criterion', default='hd', choices=['hd', 'hd95', 'dice'])
    ap.add_argument('--q', type=float, default=0.10)
    ap.add_argument('--dup', type=int, default=6)
    ap.add_argument('--replay', type=float, default=0.20)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    src = os.path.join(args.base_dir, args.subset)
    train = read_list(os.path.join(src, 'train.txt'))
    val = read_list(os.path.join(src, 'val.txt'))
    test = read_list(os.path.join(src, 'test.txt'))

    rows = {}
    with open(args.csv, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            rows[norm(r['case'])] = r

    missing = [c for c in train if norm(c) not in rows]
    if missing:
        raise SystemExit('csv 缺少 %d 个训练病例，例如 %s' % (len(missing), missing[:3]))

    ordered = sorted(train, key=lambda c: float(rows[norm(c)][args.criterion]), reverse=True)
    n_hard = max(1, int(round(len(train) * args.q)))
    hard = ordered[:n_hard]
    rest = ordered[n_hard:]
    n_rep = max(1, int(round(len(rest) * args.replay)))
    rng = random.Random(args.seed)
    replay = rng.sample(rest, n_rep)

    out_train = [c for c in hard for _ in range(args.dup)] + replay
    rng.shuffle(out_train)

    out = os.path.join(args.out, args.subset)
    os.makedirs(out, exist_ok=True)
    for name, lines in (('train.txt', out_train), ('val.txt', val), ('test.txt', test)):
        with open(os.path.join(out, name), 'w', encoding='utf-8', newline='\n') as f:
            f.write('\n'.join(lines) + '\n')
    print('%s: train=%d unique=%d hard=%d(%s top%.0f%%) replay=%d dup=%d -> %s'
          % (args.subset, len(out_train), len(set(out_train)), n_hard,
             args.criterion, args.q * 100, n_rep, args.dup, out))


if __name__ == '__main__':
    main()
