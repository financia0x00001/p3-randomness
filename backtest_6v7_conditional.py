# -*- coding: utf-8 -*-
"""
backtest_6v7_conditional.py — 条件投注下6码vs7码经济性对比

核心问题：7码命中率更高，但成本也更高（70元 vs 40元）。
命中率的提升能否跑赢成本上升？不同置信度阈值下结果如何？
"""
import sys
from pathlib import Path
from collections import Counter, defaultdict

sys.path.insert(0, str(Path(__file__).parent / 'pl3'))
sys.path.insert(0, str(Path(__file__).parent))

import predictor_v10 as v10


def parse_line(line):
    parts = line.strip().split()
    if len(parts) >= 5:
        try:
            return [int(parts[2]), int(parts[3]), int(parts[4])]
        except ValueError:
            return None
    return None


def classify_type(digits):
    c = Counter(digits)
    counts = sorted(c.values(), reverse=True)
    if counts[0] == 3:
        return 'baozi'
    elif counts[0] == 2:
        return 'zu3'
    else:
        return 'zu6'


def build_cumulative_cpt(draws, end_idx, fb_thresh):
    """从draws[0:end_idx]累积构建双期BS CPT + 单期fallback CPT"""
    cpt2 = defaultdict(lambda: Counter())
    tot2 = Counter()
    cpt1 = defaultdict(lambda: Counter())
    tot1 = Counter()
    for j in range(end_idx - 1):
        prev = v10._bs_pat(draws[j-1]) if j > 0 else v10._bs_pat(draws[0])
        curr = v10._bs_pat(draws[j])
        key = (prev, curr)
        for d in draws[j+1]:
            cpt2[key][d] += 1
        tot2[key] += 3
        for d in draws[j+1]:
            cpt1[curr][d] += 1
        tot1[curr] += 3
    return (cpt2, tot2, cpt1, tot1)


def main():
    filepath = r'D:\ai\p3yc\pl3开奖历史.txt'
    with open(filepath, 'r', encoding='utf-8') as f:
        all_draws = [parsed for line in f if (parsed := parse_line(line))]

    n = len(all_draws)
    print(f"有效开奖数: {n}")
    print(f"回测期数: {n - 100}\n")

    COST = {6: 40, 7: 70}
    REWARD = 173
    conf_thresholds = [0.0, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0]

    # 第一轮：先跑全量无条件的，记录每个i的预测结果
    # 这样多个阈值可以复用
    print("正在回测...")
    results = {}  # {i: {conf, top6, top7, actual, ctype}}
    for i in range(100, n):
        if (i - 100) % 1000 == 0:
            print(f"  进度: {i-100}/{n-100}")
        cpt_data = build_cumulative_cpt(all_draws, i, v10.CURRENT_PARAMS['fallback_threshold'])
        result = v10.predict_6nums(all_draws, cpt_data, i)
        ranked = result['ranked']
        actual = all_draws[i]
        results[i] = {
            'conf': result['confidence'],
            'top6': set(d for d, _ in ranked[:6]),
            'top7': set(d for d, _ in ranked[:7]),
            'actual': actual,
            'ctype': classify_type(actual),
        }

    print("\n" + "=" * 80)
    print("  条件投注回测：6码 vs 7码 (v10 模型, 累积CPT)")
    print("=" * 80)

    print(f"\n{'阈值':>6} | {'6码ROI':>8} | {'7码ROI':>8} | {'6码hr':>9} | {'7码hr':>9} | "
          f"{'6净利':>8} | {'7净利':>8} | {'6次数':>6} | {'7次数':>6} | {'提升(hr)':>8} | {'提升(ROI)':>8}")
    print("  " + "-" * 100)

    for thresh in conf_thresholds:
        zu6 = {6: {'hit': 0, 'total': 0, 'invest': 0, 'reward': 0},
               7: {'hit': 0, 'total': 0, 'invest': 0, 'reward': 0}}

        for i, r in results.items():
            if r['ctype'] != 'zu6' or r['conf'] < thresh:
                continue
            actual_set = set(r['actual'])
            for k in (6, 7):
                zu6[k]['total'] += 1
                zu6[k]['invest'] += COST[k]
                if actual_set.issubset(r[f'top{k}']):
                    zu6[k]['hit'] += 1
                    zu6[k]['reward'] += REWARD

        roi6 = (zu6[6]['reward'] - zu6[6]['invest']) / zu6[6]['invest'] * 100 if zu6[6]['invest'] else 0
        roi7 = (zu6[7]['reward'] - zu6[7]['invest']) / zu6[7]['invest'] * 100 if zu6[7]['invest'] else 0
        hr6 = zu6[6]['hit'] / zu6[6]['total'] * 100 if zu6[6]['total'] else 0
        hr7 = zu6[7]['hit'] / zu6[7]['total'] * 100 if zu6[7]['total'] else 0
        profit6 = zu6[6]['reward'] - zu6[6]['invest']
        profit7 = zu6[7]['reward'] - zu6[7]['invest']
        cnt6 = zu6[6]['total']
        cnt7 = zu6[7]['total']

        thr_mark = '*all' if thresh == 0.0 else f'{thresh:>4.1f}'
        print(f'{thr_mark:>6} | {roi6:>7.2f}% | {roi7:>7.2f}% | {hr6:>8.2f}% | {hr7:>8.2f}% | '
              f'{profit6:>+7,d} | {profit7:>+7,d} | {cnt6:>6d} | {cnt7:>6d} | '
              f'{hr7-hr6:>+7.2f}% | {roi7-roi6:>+7.2f}%')

    # 额外分析：7码在各种阈值下是否优于6码的"每个阈值"对比
    print("\n" + "=" * 80)
    print("  关键结论分析")
    print("=" * 80)

    # 6码盈亏平衡命中率 = 23.12% (40/173)
    # 7码盈亏平衡命中率 = 40.46% (70/173)
    breakeven6 = 40 / 173 * 100
    breakeven7 = 70 / 173 * 100
    print(f"\n  6码盈亏平衡: {breakeven6:.2f}%")
    print(f"  7码盈亏平衡: {breakeven7:.2f}%")

    # 计算7码每期额外成本换来的额外命中率
    print(f"\n  7码相对6码：")
    for thresh in conf_thresholds:
        # 重新统计一次
        s6 = {'hit': 0, 'total': 0}
        s7 = {'hit': 0, 'total': 0}
        for i, r in results.items():
            if r['ctype'] != 'zu6' or r['conf'] < thresh:
                continue
            actual_set = set(r['actual'])
            s6['total'] += 1
            s7['total'] += 1
            if actual_set.issubset(r['top6']):
                s6['hit'] += 1
            if actual_set.issubset(r['top7']):
                s7['hit'] += 1

        if s6['total'] == 0:
            continue
        hr6 = s6['hit'] / s6['total'] * 100
        hr7 = s7['hit'] / s7['total'] * 100
        extra_hits = s7['hit'] - s6['hit']
        extra_cost_per = (COST[7] - COST[6]) * s6['total']  # 额外总成本
        extra_reward = extra_hits * REWARD  # 额外中奖收入
        marginal_roi = (extra_reward - extra_cost_per) / extra_cost_per * 100 if extra_cost_per else 0
        thr_mark = '*' if thresh == 0.0 else f'{thresh}'
        print(f"    阈值{thr_mark:>4}: 额外命中{extra_hits:>4d}次, 额外成本{extra_cost_per:>+7,d}元, "
              f"边际ROI={marginal_roi:>+6.2f}%")

    # 最佳策略对比
    print("\n  最佳策略（按ROI排序）:")
    strategies = []
    for thresh in conf_thresholds:
        for k in (6, 7):
            s = {'hit': 0, 'total': 0, 'invest': 0, 'reward': 0}
            for i, r in results.items():
                if r['ctype'] != 'zu6' or r['conf'] < thresh:
                    continue
                actual_set = set(r['actual'])
                s['total'] += 1
                s['invest'] += COST[k]
                if actual_set.issubset(r[f'top{k}']):
                    s['hit'] += 1
                    s['reward'] += REWARD
            if s['total'] > 0:
                roi = (s['reward'] - s['invest']) / s['invest'] * 100
                strategies.append((roi, k, thresh, s['hit'], s['total'], s['reward'] - s['invest']))

    strategies.sort(reverse=True)
    for i, (roi, k, thresh, hit, total, profit) in enumerate(strategies[:10]):
        label = f"{'*' if thresh == 0.0 else ''}{k}码@conf>={thresh}"
        print(f"    {i+1}. {label:<20} ROI={roi:>7.2f}%  净利润={profit:>+6,d}元  "
              f"命中率={hit/total*100:.2f}% ({hit}/{total})")


if __name__ == '__main__':
    main()