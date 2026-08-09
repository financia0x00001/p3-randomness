#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
排列三全模式历史规律分析
对所有可能的三位数字组合进行系统性历史数据分析
"""
import sys
from collections import Counter, defaultdict
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))


def load_data(filepath='pl3开奖历史.txt'):
    issues = []
    draws = []
    dates = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                issue = int(parts[0])
                date = parts[1]
                b, t, g = int(parts[2]), int(parts[3]), int(parts[4])
                issues.append(issue)
                draws.append([b, t, g])
                dates.append(date)
            except ValueError:
                pass
    return issues, draws, dates


def get_sorted_str(draw):
    return ''.join(map(str, sorted(draw)))


def get_exact_str(draw):
    return f"{draw[0]}{draw[1]}{draw[2]}"


def classify_type(draw):
    s = set(draw)
    if len(s) == 1: return 'baodizi'
    elif len(s) == 2: return 'zu3'
    else: return 'zu6'


def generate_all_patterns():
    """生成所有可能的三位数字模式"""
    exact_patterns = [f"{h}{t}{g}" for h in range(10) for t in range(10) for g in range(10)]

    sorted_patterns = []
    for d1 in range(10):
        for d2 in range(d1+1, 10):
            for d3 in range(d2+1, 10):
                sorted_patterns.append(f"{d1}{d2}{d3}")

    return exact_patterns, sorted_patterns


def analyze_all_patterns(issues, draws, dates):
    results = {
        'exact': {},
        'sorted': {}
    }

    print("  Building pattern index...")

    # 记录每个模式出现的位置
    for i, draw in enumerate(draws):
        exact_str = get_exact_str(draw)
        sorted_str = get_sorted_str(draw)

        if exact_str not in results['exact']:
            results['exact'][exact_str] = {'count': 0, 'next_shapes': Counter(), 'next_digits': Counter(), 'dates': []}
        results['exact'][exact_str]['count'] += 1
        results['exact'][exact_str]['dates'].append(dates[i])

        if sorted_str not in results['sorted']:
            results['sorted'][sorted_str] = {'count': 0, 'next_shapes': Counter(), 'next_digits': Counter(), 'dates': []}
        results['sorted'][sorted_str]['count'] += 1
        results['sorted'][sorted_str]['dates'].append(dates[i])

    # 计算每期之后的下期结果
    for i in range(len(draws) - 1):
        next_draw = draws[i + 1]
        next_shape = classify_type(next_draw)
        exact_str = get_exact_str(draws[i])
        sorted_str = get_sorted_str(draws[i])

        if exact_str in results['exact']:
            results['exact'][exact_str]['next_shapes'][next_shape] += 1
            results['exact'][exact_str]['next_digits'].update(next_draw)

        if sorted_str in results['sorted']:
            results['sorted'][sorted_str]['next_shapes'][next_shape] += 1
            results['sorted'][sorted_str]['next_digits'].update(next_draw)

    return results


def report_top_patterns(results, top_n=10):
    print("\n" + "=" * 70)
    print("HIGHEST FREQUENCY PATTERNS (Exact Order)")
    print("=" * 70)

    exact_freq = [(k, v['count']) for k, v in results['exact'].items()]
    exact_freq.sort(key=lambda x: (-x[1], x[0]))

    print(f"\nTop {top_n} most frequent exact patterns:")
    for pattern, count in exact_freq[:top_n]:
        data = results['exact'][pattern]
        print(f"  {pattern}: {count} times | Next shapes: {dict(data['next_shapes'])}")

    print("\n" + "=" * 70)
    print("HIGHEST FREQUENCY PATTERNS (Sorted / Zu Liu)")
    print("=" * 70)

    sorted_freq = [(k, v['count']) for k, v in results['sorted'].items()]
    sorted_freq.sort(key=lambda x: (-x[1], x[0]))

    print(f"\nTop {top_n} most frequent sorted patterns:")
    for pattern, count in sorted_freq[:top_n]:
        data = results['sorted'][pattern]
        print(f"  {pattern}: {count} times | Next shapes: {dict(data['next_shapes'])}")


def find_interesting_patterns(results, threshold=20):
    interesting = []

    for pattern, data in results['sorted'].items():
        if data['count'] >= threshold:
            total = sum(data['next_shapes'].values())
            zu6_count = data['next_shapes'].get('zu6', 0)
            zu6_rate = zu6_count / total if total > 0 else 0

            # 检查是否有显著的形态偏离
            if abs(zu6_rate - 0.71) > 0.15 or zu6_count == 0:
                interesting.append({
                    'pattern': pattern,
                    'type': 'sorted',
                    'count': data['count'],
                    'zu6_rate': zu6_rate,
                    'next_shapes': dict(data['next_shapes']),
                    'next_digits': dict(data['next_digits'])
                })

    return interesting


def analyze_user_patterns(results):
    """专门分析用户关心的模式"""
    user_patterns = ['056', '273']  # 精确顺序

    print("\n" + "=" * 70)
    print("USER-SPECIFIC PATTERN ANALYSIS")
    print("=" * 70)

    for pattern in user_patterns:
        print(f"\n--- Pattern: {pattern} ---")

        # 精确匹配（exact）
        if pattern in results['exact']:
            data = results['exact'][pattern]
            print(f"  Exact order match: appears {data['count']} times")
            print(f"  Next shape distribution: {dict(data['next_shapes'])}")
            print(f"  Most common next digit: {data['next_digits'].most_common(3)}")

        # 组六匹配（sorted）
        sorted_p = ''.join(sorted(pattern))
        if sorted_p in results['sorted']:
            data = results['sorted'][sorted_p]
            print(f"  Sort-match (pattern {sorted_p}): appears {data['count']} times")
            print(f"  Next shape distribution: {dict(data['next_shapes'])}")
            print(f"  Most common next digits: {data['next_digits'].most_common(3)}")


def main():
    print("=" * 70)
    print("  排列三全模式历史规律分析")
    print("  Systematic analysis of all 1000 three-digit patterns")
    print("=" * 70)

    print("\nLoading historical data...")
    issues, draws, dates = load_data()
    print(f"  Total draws: {len(draws)} ({issues[0]}-{issues[-1]})")

    print("\nAnalyzing all patterns...")
    results = analyze_all_patterns(issues, draws, dates)

    # 报告高频模式
    report_top_patterns(results, top_n=10)

    # 特殊分析用户关注的模式
    analyze_user_patterns(results)

    # 发现有趣模式
    print("\n" + "=" * 70)
    print("INTERESTING PATTERNS (Statistically Anomalous)")
    print("=" * 70)

    interesting = find_interesting_patterns(results, threshold=20)
    if interesting:
        print(f"\nFound {len(interesting)} statistically interesting patterns:")
        for item in interesting[:10]:
            print(f"\n  Pattern {item['pattern']} (appears {item['count']} times):")
            print(f"    Zu6 rate: {item['zu6_rate']*100:.1f}% (vs overall ~71%)")
            print(f"    Next shapes: {item['next_shapes']}")
            print(f"    Top 3 next digits: {Counter(item['next_digits']).most_common(3)}")
    else:
        print("  No significantly anomalous patterns found (threshold: 20 appearances)")

    # 保存完整结果
    serializable = {}
    for ptype, pdata in results.items():
        serializable[ptype] = {}
        for pat, data in pdata.items():
            serializable[ptype][pat] = {
                'count': data['count'],
                'next_shapes': dict(data['next_shapes']),
                'next_digits': dict(data['next_digits']),
                'dates': data['dates'][:20],
                'sample_size_for_next': sum(data['next_shapes'].values())
            }

    with open('all_pattern_analysis_results.json', 'w', encoding='utf-8') as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)

    print(f"\nResults saved to all_pattern_analysis_results.json")

    # 简要总结
    print("\n" + "=" * 70)
    print("ANALYSIS SUMMARY")
    print("=" * 70)
    print(f"\nTotal unique exact patterns analyzed: {len(results['exact'])}")
    print(f"Total unique sorted patterns analyzed: {len(results['sorted'])}")

    avg_exact = sum(v['count'] for v in results['exact'].values()) / len(results['exact'])
    avg_sorted = sum(v['count'] for v in results['sorted'].values()) / len(results['sorted'])
    print(f"\nAverage appearances per exact pattern: {avg_exact:.2f}")
    print(f"Average appearances per sorted pattern: {avg_sorted:.2f}")

    rare_exact = sum(1 for v in results['exact'].values() if v['count'] < 5)
    rare_sorted = sum(1 for v in results['sorted'].values() if v['count'] < 5)
    print(f"\nRare patterns (<5 appearances):")
    print(f"  Exact order: {rare_exact} out of {len(results['exact'])}")
    print(f"  Sorted: {rare_sorted} out of {len(results['sorted'])}")

    print("\nAnalysis complete!")
    return results


if __name__ == '__main__':
    import json
    from collections import Counter
    main()
