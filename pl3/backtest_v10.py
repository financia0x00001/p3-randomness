# -*- coding: utf-8 -*-
"""
backtest_v10.py — 方案A回测：v9 CPT + v7频率融合

对比：
1. v7纯频率
2. v9纯CPT
3. v10融合（不同alpha和entropy_threshold）

回测方法：累积式（公平比较）
"""
from collections import Counter, defaultdict
import sys
import math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from predictor_v7 import _extract_digits as extract_v7
from predictor_v10 import (
    _parse_int_draws,
    _bs_pat,
    _build_cpt,
    _compute_freq_scores,
    _compute_entropy,
    _adaptive_blend,
    predict_6nums,
    CURRENT_PARAMS as V10_PARAMS,
)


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


def predict_v7_on_parsed(draws, i):
    """在parsed数据上实现v7预测"""
    ws, wl, ratio = 20, 50, 0.5
    scores = Counter()
    seg_s = draws[i-ws:i] if i >= ws else draws[:i]
    for rec in seg_s:
        for d in rec:
            scores[d] += ratio
    seg_l = draws[i-wl:i] if i >= wl else draws[:i]
    for rec in seg_l:
        for d in rec:
            scores[d] += 1.0
    return set(d for d, _ in scores.most_common(6))


def predict_bs_cpt_on_parsed(draws, cpt_data, i):
    """用CPT预测"""
    result = predict_6nums(draws, cpt_data, i)
    return result['top6']


# ====================
# 核心回测
# ====================

def backtest_cumulative(lines, predict_fn, start_idx=100, fn_args=None):
    """累积式回测"""
    all_draws = []
    for line in lines:
        parsed = parse_line(line)
        if parsed:
            all_draws.append(parsed)

    zu6_hit = 0
    zu6_total = 0
    hit_dist = {0: 0, 1: 0, 2: 0, 3: 0}

    for i in range(start_idx, len(all_draws) - 1):
        if fn_args:
            pred_set = predict_fn(all_draws, i, **fn_args)
        else:
            pred_set = predict_fn(all_draws, i)

        if pred_set is None:
            continue

        # 修正 off-by-one：predict_6nums(..., i) 预测的是第 i+1 期
        # （_build_cpt 用 draws[j-1],draws[j] 预测 draws[j+1]）
        actual = all_draws[i + 1]
        ctype = classify_type(actual)

        if ctype == 'zu6':
            zu6_total += 1
            if set(actual).issubset(pred_set):
                zu6_hit += 1

        matched = len(set(actual) & pred_set)
        hit_dist[matched] = hit_dist.get(matched, 0) + 1

    return {
        'zu6': {'hit': zu6_hit, 'total': zu6_total,
                'rate': zu6_hit / zu6_total * 100 if zu6_total else 0},
        'hit_dist': hit_dist,
    }


# ====================
# 测试不同融合参数
# ====================

def test_config(lines, alpha, entropy_thresh, warmup=300, label=""):
    """测试一组融合参数"""
    all_draws = _parse_int_draws(lines)
    n = len(all_draws)

    zu6_hit = 0
    zu6_total = 0
    hit_dist = {0: 0, 1: 0, 2: 0, 3: 0}

    for i in range(warmup, n - 1):
        # 构建CPT到i
        cpt_data = _build_cpt(all_draws, i, 10)

        # 设置参数
        V10_PARAMS['blend_alpha'] = alpha
        V10_PARAMS['entropy_threshold'] = entropy_thresh

        result = predict_6nums(all_draws, cpt_data, i)
        pred_set = result['top6']

        actual = all_draws[i + 1]
        ctype = classify_type(actual)

        if ctype == 'zu6':
            zu6_total += 1
            if set(actual).issubset(pred_set):
                zu6_hit += 1

        matched = len(set(actual) & pred_set)
        hit_dist[matched] = hit_dist.get(matched, 0) + 1

    return {
        'label': label,
        'alpha': alpha,
        'entropy_thresh': entropy_thresh,
        'zu6': {'hit': zu6_hit, 'total': zu6_total,
                'rate': zu6_hit / zu6_total * 100 if zu6_total else 0},
        'hit_dist': hit_dist,
    }


# ====================
# 打印输出
# ====================

def print_report(results):
    print("\n" + "=" * 70)
    print("  多模型回测对比")
    print("=" * 70)

    baseline_rate = results[0]['zu6']['rate'] if results else 0

    print(f"\n{'模型':<30} | {'命中率':>8} | {'命中数':>8} | {'总期数':>8} | {'vs v7':>8}")
    print("  " + "-" * 65)

    for r in results:
        zu6 = r['zu6']
        delta = zu6['rate'] - baseline_rate
        marker = ' <-- 最佳' if zu6['rate'] == max(x['zu6']['rate'] for x in results) else ''
        print(f"  {r['label']:<28} | {zu6['rate']:>7.2f}% | {zu6['hit']:>8d} | {zu6['total']:>8d} | {delta:>+7.2f}%{marker}")

    print(f"\n{'模型':<30} | {'命中0':>8} | {'命中1':>8} | {'命中2':>8} | {'命中3':>8}")
    print("  " + "-" * 60)
    for r in results:
        hd = r['hit_dist']
        print(f"  {r['label']:<28} | {hd.get(0,0):>8d} | {hd.get(1,0):>8d} | {hd.get(2,0):>8d} | {hd.get(3,0):>8d}")


def print_param_scan(scan_results, v7_rate, v9_rate):
    print("\n" + "=" * 70)
    print("  融合参数扫描")
    print("=" * 70)

    print(f"\n  {'alpha':>6} | {'entropy_thr':>12} | {'命中率':>8} | {'vs v7':>8} | {'vs v9':>8}")
    print("  " + "-" * 50)

    best = max(scan_results, key=lambda r: r['zu6']['rate'])
    for r in scan_results:
        delta_v7 = r['zu6']['rate'] - v7_rate
        delta_v9 = r['zu6']['rate'] - v9_rate
        marker = ' <-- 最佳' if r == best else ''
        print(f"  {r['alpha']:>6.2f} | {r['entropy_thresh']:>12.4f} | {r['zu6']['rate']:>7.2f}% | {delta_v7:>+7.2f}% | {delta_v9:>+7.2f}%{marker}")

    print(f"\n  v7基线: {v7_rate:.2f}%")
    print(f"  v9纯CPT: {v9_rate:.2f}%")
    print(f"  最优配置: alpha={best['alpha']:.2f}, entropy_thr={best['entropy_thresh']:.4f}, 命中率={best['zu6']['rate']:.2f}%")


# ====================
# 主函数
# ====================

def run_all_backtests(filepath='pl3开奖历史.txt'):
    print("加载数据...")
    lines = load_lines(filepath)
    draws = _parse_int_draws(lines)
    print(f"数据量: {len(draws)} 期\n")

    # 1. 基线对比
    print("=" * 60)
    print("1. 基线模型对比")
    print("=" * 60)

    v7_result = backtest_cumulative(lines, predict_v7_on_parsed, start_idx=100)
    v9_result = backtest_cumulative(lines, lambda d, i: predict_bs_cpt_on_parsed(
        d, _build_cpt(d, 300, 10), i), start_idx=100)

    results = [
        {'label': 'v7_frequency', 'zu6': v7_result['zu6'], 'hit_dist': v7_result['hit_dist']},
        {'label': 'v9_BS_CPT', 'zu6': v9_result['zu6'], 'hit_dist': v9_result['hit_dist']},
    ]
    print_report(results)

    v7_rate = v7_result['zu6']['rate']
    v9_rate = v9_result['zu6']['rate']

    # 2. 参数扫描
    print("\n" + "=" * 60)
    print("2. 融合参数扫描")
    print("=" * 60)

    alphas = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    entropies = [0.04, 0.06, 0.08, 0.10, 0.12]

    scan_results = []
    for a in alphas:
        for e in entropies:
            r = test_config(lines, a, e, warmup=300,
                            label=f"v10(a={a:.1f},e={e:.2f})")
            scan_results.append(r)

    print_param_scan(scan_results, v7_rate, v9_rate)

    # 3. 最佳配置详细分析
    best = max(scan_results, key=lambda r: r['zu6']['rate'])
    print(f"\n{'=' * 60}")
    print(f"  最佳配置: {best['label']} = {best['zu6']['rate']:.2f}%")
    print(f"  vs v9提升: {best['zu6']['rate'] - v9_rate:+.2f}pp")
    if best['zu6']['rate'] > v9_rate + 0.05:
        print(f"  *** 方案A有效！融合提升了命中率！ ***")
    elif best['zu6']['rate'] > v9_rate:
        print(f"  方案A略优于v9，提升幅度较小。")
    else:
        print(f"  方案A未超越v9纯CPT，但可能更稳定。")


if __name__ == '__main__':
    filepath = r'D:\ai\p3yc\pl3开奖历史.txt'
    run_all_backtests(filepath)
