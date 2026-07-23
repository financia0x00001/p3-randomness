# -*- coding: utf-8 -*-
"""
探索位置独立性 — 百位/十位/个位是否有独立规律

目的：验证是否值得做"分位置预测"（思路D的核心）
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'pl3'))

from collections import Counter


def load_lines(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.readlines()


def analyze_position_frequency(lines):
    """分析每个位置的数字分布"""
    bai = []
    shi = []
    ge = []

    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 5:
            bai.append(parts[2])
            shi.append(parts[3])
            ge.append(parts[4])

    print("=" * 70)
    print(" 一、各位置数字频率分布")
    print("=" * 70)

    for name, digits in [("百位", bai), ("十位", shi), ("个位", ge)]:
        c = Counter(digits)
        total = len(digits)
        print(f"\n{name} ({total}期):")
        for d in range(10):
            cnt = c.get(str(d), 0)
            pct = cnt / total * 100
            bar = '#' * int(pct / 2)
            print(f"  {d}: {cnt:4d} ({pct:.2f}%) {bar}")


def analyze_position_patterns(lines):
    """分析位置间的关联性"""
    print("\n" + "=" * 70)
    print(" 二、位置间相关性分析")
    print("=" * 70)

    pairs = {'百+十': [], '百+个': [], '十+个': []}

    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 5:
            b, s, g = parts[2], parts[3], parts[4]
            pairs['百+十'].append((b, s))
            pairs['百+个'].append((b, g))
            pairs['十+个'].append((s, g))

    for label, pair_list in pairs.items():
        # 计算条件概率：如果百位是X，十位最可能是什么？
        conditional = Counter()
        for b, s in pair_list:
            conditional[(b, s)] += 1

        # 对于每个前驱数字，找出最常见的后继
        best_predictions = Counter()
        for pred_digit in map(str, range(10)):
            successor_counts = Counter()
            total = 0
            for (p, s), cnt in conditional.items():
                if p == pred_digit:
                    successor_counts[s] = cnt
                    total += cnt
            if total > 0:
                most_common = successor_counts.most_common(3)
                best_predictions[f"{pred_digit}->{most_common[0][0]}"] += 1

        # 简化：随机猜一个位置，另一个位置猜中的概率
        all_digits = ''.join(b + s for b, s in pair_list)
        unique_count = len(set(pair_list))
        print(f"\n{label}: {len(pair_list)}个样本, {unique_count}种组合")
        print(f"  理论均匀分布: 每种组合约{len(pair_list)/100:.1f}次")

        # 找最不均匀的组合（如果有明显规律）
        pair_counter = Counter(pair_list)
        most_common_items = pair_counter.most_common()
        if most_common_items:
            max_pair = most_common_items[0]
            min_freq = most_common_items[-1]
            print(f"  最常见: {max_pair[0]} ({max_pair[1]}次)")
            print(f"  最少见: {min_freq[0]} ({min_freq[1]}次)")


def analyze_position_hot_cold(lines):
    """分析各位置的冷热号变化"""
    print("\n" + "=" * 70)
    print(" 三、各位置近期冷热号（最近50期）")
    print("=" * 70)

    window = 50
    recent = lines[-window:]

    for pos_name, pos_idx in [("百位", 2), ("十位", 3), ("个位", 4)]:
        digits = []
        for line in recent:
            parts = line.strip().split()
            if len(parts) >= 5:
                digits.append(parts[pos_idx])

        c = Counter(digits)
        hot = c.most_common(5)
        cold = c.most_common()[-5:]
        cold.reverse()

        print(f"\n{pos_name}最近{window}期:")
        print(f"  热号: {[(d, n) for d, n in hot]}")
        print(f"  冷号: {[(d, n) for d, n in cold]}")


def analyze_position_omission(lines):
    """分析遗漏值与下期开奖的关系"""
    print("\n" + "=" * 70)
    print(" 四、遗漏值分析（最近100期各位置的遗漏分布）")
    print("=" * 70)

    recent = lines[-100:]
    for pos_name, pos_idx in [("百位", 2), ("十位", 3), ("个位", 4)]:
        print(f"\n{pos_name}:")
        miss_dist = Counter()
        for i, line in enumerate(recent):
            parts = line.strip().split()
            if len(parts) >= 5:
                actual = parts[pos_idx]
                # 往前找遗漏
                miss = 0
                for j in range(i - 1, -1, -1):
                    p = recent[j].strip().split()
                    if len(p) >= 5 and p[pos_idx] != actual:
                        miss += 1
                    else:
                        break
                miss_dist[miss] += 1

        total = sum(miss_dist.values())
        for m in range(6):
            cnt = miss_dist.get(m, 0)
            pct = cnt / total * 100
            print(f"  遗漏{m}期: {cnt:3d}次 ({pct:.1f}%)")


def evaluate_single_pos_prediction(lines):
    """
    评估单位置预测的可行性
    策略：用最近N期的频率预测下一个位置的数字
    然后看top_k覆盖效果
    """
    print("\n" + "=" * 70)
    print(" 五、单位置Top-K覆盖评估")
    print("=" * 70)

    for pos_name, pos_idx in [("百位", 2), ("十位", 3), ("个位", 4)]:
        print(f"\n--- {pos_name} ---")

        for window in [10, 20, 30, 50]:
            hits_top3 = 0
            hits_top5 = 0
            total = 0

            for i in range(window, len(lines) - 1):
                # 用前window期预测第i+1期
                seg = lines[i - window:i]
                digits = ''
                for line in seg:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        digits += parts[pos_idx]

                c = Counter(digits)
                top3 = [d for d, _ in c.most_common(3)]
                top5 = [d for d, _ in c.most_common(5)]

                actual = lines[i + 1].strip().split()
                if len(actual) >= 5:
                    actual_digit = actual[pos_idx]
                    total += 1
                    if actual_digit in top3:
                        hits_top3 += 1
                    if actual_digit in top5:
                        hits_top5 += 1

            rate3 = hits_top3 / total * 100 if total else 0
            rate5 = hits_top5 / total * 100 if total else 0
            print(f"  w={window:2d}: Top3覆盖{rate3:.1f}%, Top5覆盖{rate5:.1f}% "
                  f"(理论随机Top3={30:.0f}%, Top5={50:.0f}%)")


if __name__ == '__main__':
    filepath = r'D:\ai\p3yc\pl3开奖历史.txt'
    lines = load_lines(filepath)
    print(f"数据量: {len(lines)} 期\n")

    analyze_position_frequency(lines)
    analyze_position_patterns(lines)
    analyze_position_hot_cold(lines)
    analyze_position_omission(lines)
    evaluate_single_pos_prediction(lines)
