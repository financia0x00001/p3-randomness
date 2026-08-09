# -*- coding: utf-8 -*-
"""
backtest_v11_v2_vs_v10 — v11_v2 与 v10 的公平对比回测（使用累积构建 CPT）
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'pl3'))

from collections import Counter, defaultdict
import math

import predictor_v10 as mod_v10
import predictor_v11_v2 as mod_v11


def parse_line(line):
    parts = line.strip().split()
    if len(parts) >= 5:
        try:
            return [int(parts[2]), int(parts[3]), int(parts[4])]
        except ValueError:
            return None
    return None


def load_lines(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.readlines()


def classify_type(digits):
    c = Counter(digits)
    counts = sorted(c.values(), reverse=True)
    if counts[0] == 3:
        return 'baozi'
    elif counts[0] == 2:
        return 'zu3'
    else:
        return 'zu6'


def bs_pat(d):
    return tuple(x >= 5 for x in d)


def build_cpt_for_testing(draws, up_to_i):
    """为测试构建累积 CPT（与 v10/v11 的内部构建方式一致）"""
    warmup = 300
    fb_thresh = 10
    return mod_v10._build_cpt(draws, warmup, fb_thresh)


def run_backtest_v10(lines, start_idx=100):
    """v10 回测：使用原始 predict_6nums 函数"""
    all_draws = []
    for line in lines:
        parsed = parse_line(line)
        if parsed:
            all_draws.append(parsed)

    cpt_data = mod_v10._build_cpt(all_draws, 300, 10)

    zu6_hit = 0
    zu6_total = 0
    hit_dist = {0: 0, 1: 0, 2: 0, 3: 0}
    success_info = []

    for i in range(start_idx, len(all_draws) - 1):
        result = mod_v10.predict_6nums(all_draws, cpt_data, i)

        actual = all_draws[i]
        ctype = classify_type(actual)
        matched_count = len(set(actual) & result['top6'])
        hit_dist[matched_count] = hit_dist.get(matched_count, 0) + 1

        if ctype == 'zu6':
            zu6_total += 1
            if set(actual).issubset(result['top6']):
                zu6_hit += 1
                success_info.append({
                    'period': i,
                    'confidence': result['confidence'],
                    'entropy': result['entropy'],
                    'sample_count': result['sample_count'],
                    'consistency': None  # v10 无此字段
                })

    return {
        'zu6': {'hit': zu6_hit, 'total': zu6_total, 'rate': zu6_hit / zu6_total * 100 if zu6_total else 0},
        'hit_dist': hit_dist,
        'success_info': success_info,
        'all_analysis': [],  # 为每个时期收集详细分析
    }


def run_backtest_v11_v2(lines, start_idx=100):
    """v11_v2 回测：使用 predict_6nums_v11_v2 函数"""
    all_draws = []
    for line in lines:
        parsed = parse_line(line)
        if parsed:
            all_draws.append(parsed)

    cpt_data = mod_v11._build_cpt(all_draws, 300, 10)

    zu6_hit = 0
    zu6_total = 0
    hit_dist = {0: 0, 1: 0, 2: 0, 3: 0}
    success_info = []
    detailed_analysis = []  # 每个时期的详细指标

    for i in range(start_idx, len(all_draws) - 1):
        result = mod_v11.predict_6nums_v11_v2(all_draws, cpt_data, i)

        actual = all_draws[i]
        ctype = classify_type(actual)
        matched_count = len(set(actual) & result['top6'])
        hit_dist[matched_count] = hit_dist.get(matched_count, 0) + 1

        if ctype == 'zu6':
            zu6_total += 1
        if set(actual).issubset(result['top6']):
            zu6_hit += 1
            success_info.append({
                'period': i,
                'confidence': result['confidence'],
                'entropy': result['entropy'],
                'sample_count': result['sample_count'],
                'consistency_score': result.get('consistency_score', None),
            })

        # 记录该期的所有指标用于对比分析
        detailed_analysis.append({
            'period': i,
            'ctype': ctype,
            'v10_conf': None,  # 需要单独计算 v10 结果
            'v11_conf': result['confidence'],
            'v11_entropy': result['entropy'],
            'v11_sample': result['sample_count'],
            'v11_consistency': result.get('consistency_score', None),
            'v11_blend': result['blend_weight'],
            'v11_zu6_rate': result['zu_liu_rate'],
            'actual_matched': set(actual).issubset(result['top6']),
            'matched_count': matched_count,
        })

    return {
        'zu6': {'hit': zu6_hit, 'total': zu6_total, 'rate': zu6_hit / zu6_total * 100 if zu6_total else 0},
        'hit_dist': hit_dist,
        'success_info': success_info,
        'detailed_analysis': detailed_analysis,
    }


def run_parallel_comparison(lines, start_idx=100):
    """并排比较 v10 和 v11_v2 在同一组数据上的表现"""
    all_draws = []
    for line in lines:
        parsed = parse_line(line)
        if parsed:
            all_draws.append(parsed)

    # 两个模型都使用相同的 CPT 数据构建方式
    cpt_data_v10 = mod_v10._build_cpt(all_draws, 300, 10)
    cpt_data_v11 = mod_v11._build_cpt(all_draws, 300, 10)

    comparison_data = []

    print(f"\nComparing v10 vs v11_v2 on periods {start_idx} to {len(all_draws)-2}...")
    print(f"{'Period':>8} | {'Type':>6} | {'V10 Conf':>10} | {'V11 Conf':>10} | {'Consistency':>12} | {'Hit?':>8}")
    print("-" * 75)

    zu6_v10 = 0
    zu6_v10_hit = 0
    zu6_v11 = 0
    zu6_v11_hit = 0

    for i in range(start_idx, len(all_draws) - 1):
        result_v10 = mod_v10.predict_6nums(all_draws, cpt_data_v10, i)
        result_v11 = mod_v11.predict_6nums_v11_v2(all_draws, cpt_data_v11, i)

        actual = all_draws[i]
        ctype = classify_type(actual)

        # V10 metrics
        v10_match = set(actual).issubset(result_v10['top6'])
        if ctype == 'zu6':
            zu6_v10 += 1
            if v10_match:
                zu6_v10_hit += 1

        # V11 metrics
        v11_match = set(actual).issubset(result_v11['top6'])
        if ctype == 'zu6':
            zu6_v11 += 1
            if v11_match:
                zu6_v11_hit += 1

        cons_score = result_v11.get('consistency_score', 'N/A')
        v10_conf = round(result_v10['confidence'], 4)
        v11_conf = round(result_v11['confidence'], 4)

        print(f"{i:>8} | {ctype:>6} | {v10_conf:>10.4f} | {v11_conf:>10.4f} | {str(cons_score):>12} | {'Yes' if v11_match else 'No':>8}")

    # Print summary
    print("\n" + "=" * 75)
    print(f"SUMMARY:")
    print(f"  v10:  Zu6={zu6_v10}, Hit={zu6_v10_hit}, Rate={zu6_v10_hit/zu6_v10*100:.2f}% if {zu6_v10}>0 else N/A")
    print(f"  v11_v2: Zu6={zu6_v11}, Hit={zu6_v11_hit}, Rate={zu6_v11_hit/zu6_v11*100:.2f}% if {zu6_v11}>0 else N/A")

    return {
        'v10': {'total': zu6_v10, 'hit': zu6_v10_hit, 'rate': zu6_v10_hit/zu6_v10*100 if zu6_v10 > 0 else 0},
        'v11_v2': {'total': zu6_v11, 'hit': zu6_v11_hit, 'rate': zu6_v11_hit/zu6_v11*100 if zu6_v11 > 0 else 0},
    }


if __name__ == '__main__':
    filepath = 'pl3开奖历史.txt'

    print("Loading data...")
    lines = load_lines(filepath)
    draw_count = sum(1 for l in lines if parse_line(l))
    print(f"Data loaded: {draw_count} periods")

    # Run parallel comparison (more reliable for fair test)
    print("\n" + "=" * 75)
    print("PARALLEL COMPARISON: v10 vs v11_v2")
    print("=" * 75)

    results = run_parallel_comparison(lines, start_idx=100)

    print(f"\nFinal Results:")
    print(f"  v10:    {results['v10']['rate']:.2f}% ({results['v10']['hit']}/{results['v10']['total']})")
    print(f"  v11_v2: {results['v11_v2']['rate']:.2f}% ({results['v11_v2']['hit']}/{results['v11_v2']['total']})")
    print(f"  Diff:   +{results['v11_v2']['rate'] - results['v10']['rate']:.2f} pp")
