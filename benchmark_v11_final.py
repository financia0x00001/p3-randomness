#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Comprehensive backtest: v10 vs v11 on full historical data"""
import sys
sys.path.insert(0, 'pl3')
from predictor_v10 import predict_6nums as pred_v10, _build_cpt as build_cpt_v10
from predictor_v11 import predict_6nums as pred_v11, _build_cpt
from collections import Counter
import math

def parse_file(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    draws = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 5:
            try:
                draws.append([int(parts[2]), int(parts[3]), int(parts[4])])
            except: pass
    return draws

def classify_type(digits):
    c = Counter(digits)
    counts = sorted(c.values(), reverse=True)
    if counts[0] == 3: return 'baozi'
    elif counts[0] == 2: return 'zu3'
    else: return 'zu6'

def run_backtest(draws, predict_fn, cpt_builder):
    """Run backtest using provided prediction function"""
    warmup = 300
    fb_thresh = 10
    cpt_data = cpt_builder(draws, warmup, fb_thresh)

    zu6_hit = 0
    zu6_total = 0
    hit_dist = {0: 0, 1: 0, 2: 0, 3: 0}
    detailed = []  # Store all relevant analysis data

    for i in range(warmup, len(draws) - 1):
        result = predict_fn(draws, cpt_data, i)
        actual = draws[i]
        ctype = classify_type(actual)
        matched_count = len(set(actual) & result['top6'])
        hit_dist[matched_count] = hit_dist.get(matched_count, 0) + 1

        if ctype == 'zu6':
            zu6_total += 1
            if set(actual).issubset(result['top6']):
                zu6_hit += 1

        detailed.append({
            'period': i, 'ctype': ctype, 'is_zu6': (ctype=='zu6'),
            'v10_conf': None, 'v11_conf': result['confidence'],
            'entropy': result['entropy'], 'sample': result['sample_count'],
            'matched': matched_count, 'hit': (set(actual).issubset(result['top6']))
        })

    return {
        'zu6': {'hit': zu6_hit, 'total': zu6_total, 'rate': zu6_hit/zu6_total*100 if zu6_total else 0},
        'hit_dist': hit_dist,
        'detailed': detailed,
    }

# Main
print("Loading data...")
draws = parse_file('pl3开奖历史.txt')
print(f"Total draws: {len(draws)}")

# Build CPT once (same for both since we use same logic internally)
# Note: v11 and v10 build slightly different CPT, so we need separate builds
warmup = 300
fb_thresh = 10

print("\nRunning v10 backtest...")
result_v10 = run_backtest(draws, pred_v10, build_cpt_v10)

print("\nRunning v11 backtest...")
result_v11 = run_backtest(draws, pred_v11, _build_cpt)

# Print comparison
print("\n" + "=" * 70)
print("FINAL COMPARISON: v10 vs v11")
print("=" * 70)

v10_rate = result_v10['zu6']['rate']
v11_rate = result_v11['zu6']['rate']

print(f"\n{'Metric':<25} | {'v10':>10} | {'v11':>10} | {'Diff':>10}")
print("-" * 70)
print(f"{'Group-6 Hit Rate':<25} | {v10_rate:>10.2f}% | {v11_rate:>10.2f}% | {v11_rate-v10_rate:+>9.2f}pp")
print(f"{'Group-6 Hits':<25} | {result_v10['zu6']['hit']:>10d} | {result_v11['zu6']['hit']:>10d} | {result_v11['zu6']['hit']-result_v10['zu6']['hit']:>+9d}")
print(f"{'Group-6 Total':<25} | {result_v10['zu6']['total']:>10d} | {result_v11['zu6']['total']:>10d} | {'-'*9}")

# Additional analysis: entropy breakdown
print("\n--- Entropy Breakdown ---")
for low, high in [(2.0, 2.5), (2.5, 3.0), (3.0, 4.0)]:
    v10_entries = [d for d in result_v10['detailed'] if d['ctype']=='zu6' and low < d['entropy'] <= high]
    v11_entries = [d for d in result_v11['detailed'] if d['ctype']=='zu6' and low < d['entropy'] <= high]

    if v10_entries:
        v10_hits = sum(1 for e in v10_entries if e['hit'])
        print(f"Entropy [{low}-{high}]: v10={v10_hits}/{len(v10_entries)}={v10_hits/len(v10_entries)*100:.1f}%, entries={len(v10_entries)}")
    if v11_entries:
        v11_hits = sum(1 for e in v11_entries if e['hit'])
        # v11 doesn't store v10 results, but we can compute from same period
        # For simplicity, just show count
        print(f"                      : v11={v11_hits}/{len(v11_entries)}={v11_hits/len(v11_entries)*100:.1f}%")

print("\nDone! Analysis complete.")
