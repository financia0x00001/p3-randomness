# -*- coding: utf-8 -*-
"""
分析连续命中率 — 最近10期中能命中5-6期的可行性

核心思路：
- "命中"的定义：该期开奖号码的3个数字全部在预测的6个数字中
- 目标：连续10期中至少有5-6期命中
- 目前v6全量组六命中率 ~17.94%，即每期约18%概率全中
- 问题是：这些命中是随机分布的还是聚集的？

需要回答的问题：
1. 当前系统在哪些时期出现了连续命中？
2. 连续2+命中的最长 streak 是多少？
3. 如果采用"低置信跳过"策略，能否提高命中率但降低投注频率？
4. 是否存在某种模式让连续命中变得可能？
"""
from collections import Counter, defaultdict
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / 'pl3'))

from predictor_v6 import predict_6nums, classify_type


def load_lines(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.readlines()


def parse_line(line):
    parts = line.strip().split()
    if len(parts) >= 5:
        return [parts[2], parts[3], parts[4]]
    return None


def backtest_with_hit_series(lines, start_idx=100):
    """
    回测并记录每期的命中情况
    返回：每期的 (issue, number, pred, matched_count, is_hit)
    """
    results = []

    for i in range(start_idx, len(lines) - 1):
        pred = predict_6nums(lines, i)
        pred_set = set(pred['nums'])

        actual = parse_line(lines[i + 1])
        if not actual:
            continue

        ctype = classify_type(actual)
        matched = len(set(actual) & pred_set)
        is_hit = (matched == 3) and (ctype == 'zu6')

        results.append({
            'issue': lines[i + 1].strip().split()[0],
            'number': ''.join(actual),
            'type': ctype,
            'pred': pred['nums'],
            'matched': matched,
            'is_hit': is_hit,
            'confidence': pred['confidence'],
        })

    return results


def analyze_streaks(results):
    """分析连续命中streak"""
    # 只看组六
    zu6 = [r for r in results if r['type'] == 'zu6']

    print("=" * 70)
    print(" 分析1: 连续命中Streak分析（仅组六）")
    print("=" * 70)

    # 找最长连续命中 streak
    max_streak = 0
    current_streak = 0
    longest_streak_start = 0
    longest_streak_end = 0

    streak_lengths = []
    current_streak = 0
    streak_start_idx = 0

    hit_positions = []

    for idx, r in enumerate(zu6):
        if r['is_hit']:
            if current_streak == 0:
                streak_start_idx = idx
            current_streak += 1
            hit_positions.append(idx)

            if current_streak > max_streak:
                max_streak = current_streak
                longest_streak_start = streak_start_idx
                longest_streak_end = idx
        else:
            if current_streak > 0:
                streak_lengths.append((streak_start_idx, current_streak))
            current_streak = 0

    if current_streak > 0:
        streak_lengths.append((streak_start_idx, current_streak))

    print(f"\n最长连续命中: {max_streak} 期")
    if max_streak > 0:
        s = zu6[longest_streak_start]
        e = zu6[longest_streak_end]
        print(f"  起止期号: {s['issue']} ~ {e['issue']}")
        print(f"  期间: {e['issue'][:4]}年")

    # streak长度分布
    streak_dist = Counter(len(s) for s in streak_lengths)
    print(f"\n连续命中长度分布:")
    for length in sorted(streak_dist.keys(), reverse=True):
        count = streak_dist[length]
        print(f"  连续{length}期: 出现{count}次")

    # 最多命中的窗口分析
    window = 10
    best_hits_in_window = 0
    best_window_idx = 0

    print(f"\n{'='*70}")
    print(f" 分析2: 滑动窗口分析（{window}期内最多命中次数）")
    print("=" * 70)

    for i in range(len(zu6) - window):
        window_hits = sum(1 for r in zu6[i:i+window] if r['is_hit'])
        if window_hits > best_hits_in_window:
            best_hits_in_window = window_hits
            best_window_idx = i

    best_range = zu6[best_window_idx:best_window_idx + window]
    print(f"\n最优{window}期窗口: {best_range[0]['issue']} ~ {best_range[-1]['issue']}")
    print(f"  命中: {best_hits_in_window}/{len(best_range)} = {best_hits_in_window/len(best_range)*100:.1f}%")

    # 统计各命中率窗口的分布
    window_hits_dist = Counter()
    total_windows = 0
    five_or_more = 0

    for i in range(len(zu6) - window):
        hits = sum(1 for r in zu6[i:i+window] if r['is_hit'])
        window_hits_dist[hits] += 1
        total_windows += 1
        if hits >= 5:
            five_or_more += 1

    print(f"\n{window}期窗口命中率分布:")
    for hits in sorted(window_hits_dist.keys(), reverse=True):
        cnt = window_hits_dist[hits]
        pct = cnt / total_windows * 100
        marker = " <<<" if hits >= 5 else ""
        print(f"  命中{hits}期: {cnt}个窗口 ({pct:.1f}%){marker}")

    print(f"\n5+/10期窗口占比: {five_or_more}/{total_windows} = {five_or_more/total_windows*100:.1f}%")


def analyze_confidence_filtering(results):
    """
    分析低置信度过滤的效果
    思路：高置信度的期数命中率更高，如果只投高置信期数
    能否让10期内只要投就几乎都中？
    """
    zu6 = [r for r in results if r['type'] == 'zu6']

    print(f"\n{'='*70}")
    print(" 分析3: 置信度过滤效果分析")
    print("=" * 70)

    thresholds = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6]

    for thresh in thresholds:
        filtered = [r for r in zu6 if r['confidence'] >= thresh]
        if not filtered:
            print(f"\n  置信度>={thresh}: 无数据点")
            continue
        hits = sum(1 for r in filtered if r['is_hit'])
        total = len(filtered)
        rate = hits / total * 100
        print(f"  >= {thresh:.1f}: 投注{total:4d}期, 命中{hits:3d}, 率={rate:.1f}% (平均每{total//hits or 1}期1次)")


def simulate_selective_betting(results, min_confidence=1.5):
    """
    模拟选择性投注：只在高置信度时投注
    计算10期滚动内的表现
    """
    zu6 = [r for r in results if r['type'] == 'zu6']

    print(f"\n{'='*70}")
    print(f" 分析4: 选择性投注模拟 (min_confidence={min_confidence})")
    print("=" * 70)

    # 只保留置信度>=阈值的期
    bet_periods = [r for r in zu6 if r['confidence'] >= min_confidence]
    skip_periods = [r for r in zu6 if r['confidence'] < min_confidence]

    hits = sum(1 for r in bet_periods if r['is_hit'])
    total = len(bet_periods)
    rate = hits / total * 100 if total else 0

    print(f"\n  总组六期数: {len(zu6)}")
    print(f"  实际投注期数: {total} (跳过{len(skip_periods)}期, 跳过率{len(skip_periods)/len(zu6)*100:.1f}%)")
    print(f"  命中: {hits}")
    print(f"  命中率: {rate:.1f}%")

    # 计算投注间隔
    intervals = []
    last_bet = -1
    for r in zu6:
        if r['confidence'] >= min_confidence:
            if last_bet >= 0:
                intervals.append(0)  # 这一期投注了
            last_bet = 1 if r['confidence'] >= min_confidence else 0
    # 重新算间隔
    bet_indices = [i for i, r in enumerate(zu6) if r['confidence'] >= min_confidence]
    gaps = [bet_indices[i+1] - bet_indices[i] for i in range(len(bet_indices)-1)]
    if gaps:
        avg_gap = sum(gaps) / len(gaps)
        print(f"  平均投注间隔: {avg_gap:.1f}期")


def analyze_realistic_goal():
    """
    分析"10期命中5-6期"这个目标的现实意义
    """
    print(f"\n{'='*70}")
    print(" 分析5: 目标可行性评估")
    print("=" * 70)

    print("""
    目标：最近10期中至少命中5-6期（即50-60%命中率）

    当前水平：
    - v6组六命中率 ~17.94% (全量)
    - 这意味着平均每5.6期命中1期

    要达到10期5-6命中 vs 纯随机：
    - 二项分布 B(n=10, p=0.1794)，P(X>=5) ≈ 1.2%
    - 也就是说，10期里命中5期以上的概率只有约1.2%！

    关键问题：
    1. 排列三接近真随机，各期之间独立
    2. 统计方法只能微弱提升(从16.67%到18%)
    3. 想要达到50-60%命中率，理论上几乎不可能

    更现实的目标：
    A. 缩小范围：每次只投最有把握的期数（跳过70%的期）
       -> 投注30%的期数，但覆盖60-70%的命中
       -> 但这不如不投，ROI仍为负

    B. 改变策略思路：
       - 不是追求"全中3个数字"，而是"至少中1-2个"
       - 用更多注数覆盖更多组合
       - 但成本会急剧上升

    C. 组合策略（分桶法）：
       - 每天/每期用不同策略预测
       - 某些策略在特定市场环境下表现更好
       - 混合使用提高稳定性
    """)


if __name__ == '__main__':
    filepath = r'D:\ai\p3yc\pl3开奖历史.txt'
    print("加载数据...")
    lines = load_lines(filepath)
    print(f"共 {len(lines)} 期\n")

    print("开始回测（这可能需要一些时间）...")
    results = backtest_with_hit_series(lines, start_idx=100)
    zu6_count = sum(1 for r in results if r['type'] == 'zu6')
    total_hits = sum(1 for r in results if r['is_hit'])
    print(f"回测完成: {zu6_count}期组六, 命中{total_hits}期, 率{total_hits/zu6_count*100:.2f}%\n")

    analyze_streaks(results)
    analyze_confidence_filtering(results)
    simulate_selective_betting(results, min_confidence=1.5)
    analyze_realistic_goal()
