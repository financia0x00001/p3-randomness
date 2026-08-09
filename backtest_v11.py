# -*- coding: utf-8 -*-
"""
backtest_v11_vs_v10 — v11 与 v10 的公平对比回测
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'pl3'))

from collections import Counter, defaultdict
import math
import json

# Load both predictors
import predictor_v10 as predict_v10_mod
import predictor_v11 as predict_v11_mod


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


def build_cumulative_bs_cpt(draws_parsed, up_to_i):
    cpt = defaultdict(lambda: Counter())
    totals = Counter()
    for j in range(up_to_i):
        p = bs_pat(tuple(draws_parsed[j]))
        for d in draws_parsed[j + 1]:
            cpt[p][d] += 1
        totals[p] += 1
    return cpt, totals


def probs_from_cpt(cpt, totals, pat):
    total = totals.get(pat, 0)
    if total > 0:
        return {d: cpt[pat][d] / total * 10 for d in range(10)}
    return {d: 1.0 for d in range(10)}


def top6_from_probs(probs):
    return set(d for d, _ in sorted(probs.items(), key=lambda x: -x[1])[:6])


def predict_bs_agg_cumulative(draws_parsed, i):
    if i < 10 or i >= len(draws_parsed) - 1:
        return None
    bs_cpt, bs_tot = build_cumulative_bs_cpt(draws_parsed, i)
    curr_pat = bs_pat(tuple(draws_parsed[i - 1]))
    probs = probs_from_cpt(bs_cpt, bs_tot, curr_pat)
    return top6_from_probs(probs)


def predict_bs_pair_cumulative(draws_parsed, i):
    if i < 10 or i >= len(draws_parsed) - 1:
        return None
    pair_cpt, pair_tot = build_cumulative_pair_bs_cpt(draws_parsed, i)
    bs_min = 10
    prev_pat = bs_pat(tuple(draws_parsed[i - 2])) if i >= 2 else bs_pat(tuple(draws_parsed[0]))
    curr_pat = bs_pat(tuple(draws_parsed[i - 1]))
    pat = (prev_pat, curr_pat)
    total = pair_tot.get(pat, 0)
    if total < bs_min:
        bs_cpt, bs_tot = build_cumulative_bs_cpt(draws_parsed, i)
        probs = probs_from_cpt(bs_cpt, bs_tot, curr_pat)
    else:
        probs = probs_from_cpt(pair_cpt, pair_tot, pat)
    return top6_from_probs(props)


def build_cumulative_pair_bs_cpt(draws_parsed, up_to_i):
    cpt = defaultdict(lambda: Counter())
    totals = Counter()
    for j in range(up_to_i):
        prev = bs_pat(tuple(draws_parsed[j - 1])) if j > 0 else bs_pat(tuple(draws_parsed[0]))
        curr = bs_pat(tuple(draws_parsed[j]))
        pat = (prev, curr)
        for d in draws_parsed[j + 1]:
            cpt[pat][d] += 1
        totals[pat] += 1
    return cpt, totals


def predict_v7_on_parsed(draws_parsed, i):
    ws, wl, ratio = 20, 50, 0.5
    scores = Counter()
    seg_s = draws_parsed[i - ws:i] if i >= ws else draws_parsed[:i]
    for rec in seg_s:
        for d in rec:
            scores[d] += ratio
    seg_l = draws_parsed[i - wl:i] if i >= wl else draws_parsed[:i]
    for rec in seg_l:
        for d in rec:
            scores[d] += 1.0
    return set(d for d, _ in scores.most_common(6))


def run_backtest_v10(lines, start_idx=100):
    """运行 v10 的回测（使用 existing predict_6nums）"""
    all_draws = []
    for line in lines:
        parsed = parse_line(line)
        if parsed:
            all_draws.append(parsed)

    # Build CPT using full history
    warmup = 300
    fb_thresh = 10
    cpt_data = predict_v10_mod._build_cpt(all_draws, warmup, fb_thresh)

    zu6_hit = 0
    zu6_total = 0
    hit_dist = {0: 0, 1: 0, 2: 0, 3: 0}
    success_cases = []  # v11 specific: track success cases with details

    for i in range(start_idx, len(all_draws) - 1):
        # Use v10 prediction function
        result = predict_v10_mod.predict_6nums(all_draws, cpt_data, i)

        actual = all_draws[i]
        ctype = classify_type(actual)
        matched_count = len(set(actual) & result['top6'])
        hit_dist[matched_count] = hit_dist.get(matched_count, 0) + 1

        if ctype == 'zu6':
            zu6_total += 1
            if set(actual).issubset(result['top6']):
                zu6_hit += 1
                success_cases.append({
                    'period': i,
                    'issue': str(i),
                    'actual': actual,
                    'result': result
                })

    return {
        'zu6': {'hit': zu6_hit, 'total': zu6_total, 'rate': zu6_hit / zu6_total * 100 if zu6_total else 0},
        'hit_dist': hit_dist,
        'success_cases': success_cases,
    }


def run_backtest_v11(lines, start_idx=100):
    """运行 v11 的回测（需要实现 v11 的预测逻辑）"""
    all_draws = []
    for line in lines:
        parsed = parse_line(line)
        if parsed:
            all_draws.append(parsed)

    # Build CPT
    warmup = 300
    fb_thresh = 10
    cpt_data = predict_v11_mod._build_cpt(all_draws, warmup, fb_thresh)

    zu6_hit = 0
    zu6_total = 0
    hit_dist = {0: 0, 1: 0, 2: 0, 3: 0}
    success_cases = []

    for i in range(start_idx, len(all_draws) - 1):
        # Use v11 prediction function (note: function name is predict_6nums_v11)
        result = predict_v11_mod.predict_6nums_v11(all_draws, cpt_data, i)

        actual = all_draws[i]
        ctype = classify_type(actual)
        matched_count = len(set(actual) & result['top6'])
        hit_dist[matched_count] = hit_dist.get(matched_count, 0) + 1

        if ctype == 'zu6':
            zu6_total += 1
            if set(actual).issubset(result['top6']):
                zu6_hit += 1
                success_cases.append({
                    'period': i,
                    'issue': str(i),
                    'actual': actual,
                    'result': result
                })

    return {
        'zu6': {'hit': zu6_hit, 'total': zu6_total, 'rate': zu6_hit / zu6_total * 100 if zu6_total else 0},
        'hit_dist': hit_dist,
        'success_cases': success_cases,
    }


if __name__ == '__main__':
    print("Loading data...")
    lines = load_lines('pl3开奖历史.txt')
    draw_count = sum(1 for l in lines if parse_line(l))
    print(f"Data loaded: {draw_count} periods")

    # Run both backtests
    print("\nRunning v10 backtest...")
    result_v10 = run_backtest_v10(lines, start_idx=100)

    print("\nRunning v11 backtest...")
    result_v11 = run_backtest_v11(lines, start_idx=100)

    # Print comparison
    print("\n" + "=" * 70)
    print("v10 vs v11 回测对比")
    print("=" * 70)

    v10_rate = result_v10['zu6']['rate']
    v11_rate = result_v11['zu6']['rate']

    print(f"\n{'模型':<15} | {'组六命中率':>12} | {'命中数':>8} | {'总期数':>8}")
    print("-" * 55)
    print(f"{'v10':<15} | {v10_rate:>11.2f}% | {result_v10['zu6']['hit']:>8d} | {result_v10['zu6']['total']:>8d}")
    print(f"{'v11':<15} | {v11_rate:>11.2f}% | {result_v11['zu6']['hit']:>8d} | {result_v11['zu6']['total']:>8d}")
    print(f"{'差异':<15} | {(v11_rate - v10_rate):>+9.2f} pp | {result_v11['zu6']['hit'] - result_v10['zu6']['hit']:>+8d}")

    print(f"\n命中分布:")
    print(f"{'位':>4} | {'v10':>8} | {'v11':>8}")
    print("-" * 25)
    for k in [0, 1, 2, 3]:
        print(f"{k:>4} | {result_v10['hit_dist'].get(k, 0):>8d} | {result_v11['hit_dist'].get(k, 0):>8d}")

    # Analyze why v11 might be better
    if result_v11['success_cases']:
        print(f"\nv11 成功案例分析 ({len(result_v11['success_cases'])} 例):")
        # Check consistency score correlation
        cons_scores = [c['result']['consistency_scores'] for c in result_v11['success_cases']]
        avg_cons = {}
        for d in range(10):
            avg_cons[d] = sum(c[d] for c in cons_scores) / len(cons_scores)
        print(f"  平均各数字一致性评分：{dict(sorted(avg_cons.items(), key=lambda x: -x[1]))}")
