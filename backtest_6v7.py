# -*- coding: utf-8 -*-
"""
backtest_6v7.py — 对比预测6码 vs 预测7码 的命中率与ROI

问题：把预测的号码从6个扩到7个，命中率必然上升（条件更宽），
但组六复式的成本也上升（6码=20注40元，7码=35注70元）。
本脚本验证：命中率的提升是否跑赢成本的上升（即ROI是否改善）。

投票策略采用当前最优的 v10 模型（BS CPT + v7频率自适应融合）。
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
    """从draws[0:end_idx]累积构建双期BS CPT + 单期fallback CPT（与v10逻辑一致）"""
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


def backtest(filepath, warmup=300, start_idx=100):
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    all_draws = []
    for line in lines:
        parsed = parse_line(line)
        if parsed:
            all_draws.append(parsed)

    n = len(all_draws)
    print(f"有效开奖数: {n}\n")

    # 累积式回测：对每个i用[0:i]构建CPT，预测i
    # 统计 top6 和 top7
    stats = {
        6: {'hit': 0, 'total': 0, 'hit_dist': Counter()},   # 所有期命中n个
        7: {'hit': 0, 'total': 0, 'hit_dist': Counter()},
    }
    # 组六专项（投注对象）
    zu6 = {
        6: {'hit': 0, 'total': 0},
        7: {'hit': 0, 'total': 0},
    }
    # 组三专项
    zu3 = {
        6: {'hit': 0, 'total': 0},
        7: {'hit': 0, 'total': 0},
    }

    for i in range(start_idx, n):
        cpt_data = build_cumulative_cpt(all_draws, i, v10.CURRENT_PARAMS['fallback_threshold'])
        result = v10.predict_6nums(all_draws, cpt_data, i)
        ranked = result['ranked']  # 已按分数降序
        top6 = set(d for d, _ in ranked[:6])
        top7 = set(d for d, _ in ranked[:7])

        actual = all_draws[i]
        ctype = classify_type(actual)
        actual_set = set(actual)

        for k, topk in ((6, top6), (7, top7)):
            matched = len(actual_set & topk)
            stats[k]['total'] += 1
            stats[k]['hit_dist'][matched] += 1
            # 组六：三个号都在预测集合内即命中
            if actual_set.issubset(topk):
                stats[k]['hit'] += 1
            if ctype == 'zu6':
                zu6[k]['total'] += 1
                if actual_set.issubset(topk):
                    zu6[k]['hit'] += 1
            if ctype == 'zu3':
                zu3[k]['total'] += 1
                if actual_set.issubset(topk):
                    zu3[k]['hit'] += 1

    return stats, zu6, zu3


# 组六复式成本/奖金
# 6码: C(6,3)=20注 x2 = 40元，中奖173元
# 7码: C(7,3)=35注 x2 = 70元，中奖173元
COST = {6: 40, 7: 70}
REWARD = 173


def main(filepath=r'D:\ai\p3yc\pl3开奖历史.txt'):
    stats, zu6, zu3 = backtest(filepath)

    print("=" * 72)
    print("  6码 vs 7码 回测对比 (v10模型, 累积CPT)")
    print("=" * 72)

    # 1. 全类型命中率
    print(f"\n{'指标':<28} | {'6码':>12} | {'7码':>12} | {'7码提升':>10}")
    print("  " + "-" * 66)
    for k in (6, 7):
        pass
    r6 = stats[6]['hit'] / stats[6]['total'] * 100
    r7 = stats[7]['hit'] / stats[7]['total'] * 100
    print(f"{'全类型三号全中率':<28} | {r6:>11.2f}% | {r7:>11.2f}% | {r7-r6:>+9.2f}%")
    print(f"{'全类型总数':<28} | {stats[6]['total']:>12d} | {stats[7]['total']:>12d} |")

    # 2. 命中个数分布
    print(f"\n{'命中个数分布':<28} | {'6码':>12} | {'7码':>12}")
    for m in range(4):
        c6 = stats[6]['hit_dist'].get(m, 0)
        c7 = stats[7]['hit_dist'].get(m, 0)
        print(f"{f'命中{m}个':<28} | {c6:>12d} | {c7:>12d}")

    # 3. 组六专项（投注对象）
    print(f"\n{'--- 组六专项 (投注对象) ---':<28}")
    z6 = zu6[6]['hit'] / zu6[6]['total'] * 100 if zu6[6]['total'] else 0
    z7 = zu6[7]['hit'] / zu6[7]['total'] * 100 if zu6[7]['total'] else 0
    print(f"{'组六命中率':<28} | {z6:>11.2f}% | {z7:>11.2f}% | {z7-z6:>+9.2f}%")
    print(f"{'组六总数':<28} | {zu6[6]['total']:>12d} | {zu6[7]['total']:>12d} |")

    # 组三专项
    t6 = zu3[6]['hit'] / zu3[6]['total'] * 100 if zu3[6]['total'] else 0
    t7 = zu3[7]['hit'] / zu3[7]['total'] * 100 if zu3[7]['total'] else 0
    print(f"\n{'组三命中率':<28} | {t6:>11.2f}% | {t7:>11.2f}% | {t7-t6:>+9.2f}%")
    print(f"{'组三总数':<28} | {zu3[6]['total']:>12d} | {zu3[7]['total']:>12d} |")

    # 4. ROI经济性分析（按组六复式投注）
    print(f"\n{'--- ROI经济性分析 (仅组六, 每期都投) ---':<28}")
    print(f"{'策略':<10} | {'每期成本':>8} | {'命中数':>6} | {'总投入':>10} | {'总奖金':>10} | {'净利润':>10} | {'ROI':>8}")
    print("  " + "-" * 66)
    for k in (6, 7):
        cost = COST[k]
        invest = zu6[k]['total'] * cost
        reward = zu6[k]['hit'] * REWARD
        profit = reward - invest
        roi = profit / invest * 100 if invest else 0
        print(f"{f'{k}码复式':<10} | {cost:>7}元 | {zu6[k]['hit']:>6d} | {invest:>9,}元 | {reward:>9,}元 | {profit:>+9,}元 | {roi:>7.2f}%")

    # 5. 盈亏平衡命中率
    print(f"\n{'--- 盈亏平衡分析 ---':<28}")
    for k in (6, 7):
        cost = COST[k]
        breakeven = cost / REWARD * 100
        act = (zu6[k]['hit'] / zu6[k]['total'] * 100) if zu6[k]['total'] else 0
        need = f"需命中率>{breakeven:.2f}%才盈利"
        print(f"{f'{k}码':<10} | 成本{cost}元/奖{REWARD}元 | 盈亏平衡命中率: {breakeven:.2f}% | 实际: {act:.2f}% | {'可盈利' if act > breakeven else '亏损'}")

    print(f"\n结论: 命中率提升 {z7-z6:+.2f}pp，但需对比成本上升是否划算。")


if __name__ == '__main__':
    main()