# -*- coding: utf-8 -*-
"""
v7最终探索 — 在20x0.5+50基础上精细搜索

最佳配置是 20x0.5+50 = 18.46%
这意味着短期窗口权重只有长期的1/2

让我围绕这个最优解做更精细的搜索
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'pl3'))

from collections import Counter


def load_lines(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.readlines()


def parse_line(line):
    parts = line.strip().split()
    if len(parts) >= 5:
        return [parts[2], parts[3], parts[4]]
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


def get_top6_weighted(lines, i, w1, w2, ratio):
    scores = Counter()
    seg1 = lines[i-w1:i] if i >= w1 else lines[:i]
    seg2 = lines[i-w2:i] if i >= w2 else lines[:i]
    for line in seg1:
        p = parse_line(line)
        if p:
            for d in p:
                scores[d] += ratio
    for line in seg2:
        p = parse_line(line)
        if p:
            for d in p:
                scores[d] += 1.0
    return [d for d, _ in scores.most_common(6)]


def fine_tune_ratio(lines):
    """精细搜索ratio"""
    print("=" * 70)
    print(" 精细搜索 ratio (围绕0.5)")
    print("=" * 70)

    best_rate = 0
    best_ratio = 0

    for ratio_x100 in range(20, 105, 1):
        ratio = ratio_x100 / 100.0
        zu6_hit = 0
        zu6_total = 0

        for i in range(50, len(lines) - 1):
            top6 = get_top6_weighted(lines, i, 20, 50, ratio)
            actual = parse_line(lines[i + 1])
            if not actual:
                continue
            ctype = classify_type(actual)

            if ctype == 'zu6':
                zu6_total += 1
                if set(actual).issubset(set(top6)):
                    zu6_hit += 1

        rate = zu6_hit / zu6_total * 100 if zu6_total > 0 else 0
        if rate > best_rate:
            best_rate = rate
            best_ratio = ratio
            print(f"  ratio={ratio:.2f}: {rate:.2f}% <- NEW")

    print(f"\nBest ratio: {best_ratio:.2f}, rate={best_rate:.2f}%")
    return best_ratio, best_rate


def fine_tune_windows(lines, base_w1, base_w2, base_ratio):
    """精细搜索窗口大小"""
    print(f"\n{'='*70}")
    print(f" 精细搜索窗口 (围绕 {base_w1},{base_w2}, ratio={base_ratio})")
    print("=" * 70)

    best_rate = 0
    best_config = ""

    for w1 in range(max(5, base_w1 - 10), base_w1 + 11, 1):
        for w2 in range(base_w1 + 10, min(120, base_w2 + 30), 1):
            if w2 <= w1:
                continue
            for ratio_x10 in range(int(base_ratio * 100) - 20, int(base_ratio * 100) + 21, 1):
                ratio = ratio_x10 / 100.0
                if ratio <= 0:
                    continue

                zu6_hit = 0
                zu6_total = 0

                for i in range(w2, len(lines) - 1):
                    top6 = get_top6_weighted(lines, i, w1, w2, ratio)
                    actual = parse_line(lines[i + 1])
                    if not actual:
                        continue
                    ctype = classify_type(actual)

                    if ctype == 'zu6':
                        zu6_total += 1
                        if set(actual).issubset(set(top6)):
                            zu6_hit += 1

                rate = zu6_hit / zu6_total * 100 if zu6_total > 0 else 0
                config = f"w1={w1},w2={w2},r={ratio:.2f}"
                if rate > best_rate:
                    best_rate = rate
                    best_config = config
                    print(f"  {config}: {rate:.2f}% <- NEW")

    print(f"\nBest config: {best_config} = {best_rate:.2f}%")
    return best_config, best_rate


def test_v200_single(lines):
    """测试单窗口w=200的表现"""
    print("\n" + "=" * 70)
    print(" 单窗口w=200详细测试")
    print("=" * 70)

    zu6_hit = 0
    zu6_total = 0
    hit_dist = {0: 0, 1: 0, 2: 0, 3: 0}

    for i in range(200, len(lines) - 1):
        all_d = ''
        seg = lines[i-200:i]
        for line in seg:
            p = parse_line(line)
            if p:
                all_d += ''.join(p)

        top6 = [d for d, _ in Counter(all_d).most_common(6)]
        actual = parse_line(lines[i + 1])
        if not actual:
            continue
        ctype = classify_type(actual)
        matched = len(set(actual) & set(top6))
        hit_dist[matched] = hit_dist.get(matched, 0) + 1

        if ctype == 'zu6':
            zu6_total += 1
            if set(actual).issubset(set(top6)):
                zu6_hit += 1

    rate = zu6_hit / zu6_total * 100 if zu6_total > 0 else 0
    print(f"  组六命中率: {zu6_hit}/{zu6_total} = {rate:.2f}%")
    print(f"  命中分布: 0={hit_dist[0]}, 1={hit_dist[1]}, 2={hit_dist[2]}, 3={hit_dist[3]}")
    return rate


def test_combined_strategy(lines):
    """
    组合策略：用20x0.5+50作为基础，但加入一些过滤条件

    例如：
    - 当预测的top6数字中，如果包含太多冷号（遗漏>10期），则改用更大窗口
    - 或者根据置信度动态调整top_k
    """
    print("\n" + "=" * 70)
    print(" 组合策略测试")
    print("=" * 70)

    # 策略A: 20x0.5+50基础 + 动态top_k
    for topk_low in [4, 5, 6, 7, 8]:
        for conf_threshold in [0.0, 0.5, 1.0, 1.5, 2.0]:
            zu6_hit = 0
            zu6_total = 0
            filtered = 0

            for i in range(50, len(lines) - 1):
                top6 = get_top6_weighted(lines, i, 20, 50, 0.5)
                actual = parse_line(lines[i + 1])
                if not actual:
                    continue
                ctype = classify_type(actual)

                if ctype != 'zu6':
                    continue

                zu6_total += 1

                # 计算置信度：top1得分 / 均匀分布(0.1)
                scores = Counter()
                for line in lines[i-20:i]:
                    p = parse_line(line)
                    if p:
                        for d in p:
                            scores[d] += 0.5
                for line in lines[i-50:i]:
                    p = parse_line(line)
                    if p:
                        for d in p:
                            scores[d] += 1.0

                ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
                top_score = ranked[0][1] if ranked else 0
                total = sum(scores.values()) or 1
                confidence = (ranked[0][1] / total) * 10

                if confidence < conf_threshold and topk_low < 8:
                    # 低置信时跳过或扩大范围
                    filtered += 1
                    continue

                # 根据置信度选择top_k
                if confidence >= conf_threshold:
                    k = max(topk_low, 6)
                else:
                    k = 6

                pred_set = set([d for d, _ in ranked[:k]])
                if set(actual).issubset(pred_set):
                    zu6_hit += 1

            rate = zu6_hit / zu6_total * 100 if zu6_total > 0 else 0
            if rate > 18.5:
                print(f"  topk={topk_low}, thresh={conf_threshold}: {rate:.2f}% ({filtered} filtered)")

    print(f"  v6基线: 17.94%, 20x0.5+50: 18.46%")


def test_200_vs_weighted(lines):
    """直接对比 w=200 vs 20x0.5+50"""
    print("\n" + "=" * 70)
    print(" w=200 vs 20x0.5+50 详细对比")
    print("=" * 70)

    for name, w1, w2, ratio in [("w=200", None, None, None),
                                  ("20x0.5+50", 20, 50, 0.5)]:
        zu6_hit = 0
        zu6_total = 0
        hit_dist = {0: 0, 1: 0, 2: 0, 3: 0}
        zu3_cover = 0
        zu3_total = 0

        for i in range(50, len(lines) - 1):
            if w1 is not None:
                top6 = get_top6_weighted(lines, i, w1, w2, ratio)
            else:
                all_d = ''
                seg = lines[i-200:i] if i >= 200 else lines[:i]
                for line in seg:
                    p = parse_line(line)
                    if p:
                        all_d += ''.join(p)
                top6 = [d for d, _ in Counter(all_d).most_common(6)]

            actual = parse_line(lines[i + 1])
            if not actual:
                continue
            ctype = classify_type(actual)
            matched = len(set(actual) & set(top6))
            hit_dist[matched] = hit_dist.get(matched, 0) + 1

            if ctype == 'zu6':
                zu6_total += 1
                if set(actual).issubset(set(top6)):
                    zu6_hit += 1
            elif ctype == 'zu3':
                zu3_total += 1
                if len(set(actual) & set(top6)) >= 2:
                    zu3_cover += 1

        zu6_rate = zu6_hit / zu6_total * 100 if zu6_total > 0 else 0
        zu3_rate = zu3_cover / zu3_total * 100 if zu3_total > 0 else 0
        total = sum(hit_dist.values())

        print(f"\n  {name}:")
        print(f"    组六: {zu6_hit}/{zu6_total} = {zu6_rate:.2f}%")
        print(f"    组三: {zu3_cover}/{zu3_total} = {zu3_rate:.2f}%")
        print(f"    命中分布: 0={hit_dist[0]/total*100:.1f}%, 1={hit_dist[1]/total*100:.1f}%, "
              f"2={hit_dist[2]/total*100:.1f}%, 3={hit_dist[3]/total*100:.1f}%")


if __name__ == '__main__':
    filepath = r'D:\ai\p3yc\pl3开奖历史.txt'
    lines = load_lines(filepath)
    print(f"Data: {len(lines)} periods\n")

    # 1. 精细搜索ratio
    bratio, brate = fine_tune_ratio(lines)

    # 2. 对比w=200和20x0.5+50
    test_200_vs_weighted(lines)

    # 3. 组合策略
    test_combined_strategy(lines)
