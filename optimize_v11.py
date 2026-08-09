#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v11 parameter optimization - systematic search for best blend parameters"""
import sys
sys.path.insert(0, 'pl3')
from predictor_v10 import CURRENT_PARAMS as p10, _build_cpt, predict_6nums as pred_v10
from predictor_v11 import CURRENT_PARAMS as p11, _build_cpt as build_v11, predict_6nums as pred_v11
from collections import Counter
import math
import itertools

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
    return 'zu6' if counts[0] == 1 else ('baozi' if counts[0] == 3 else 'zu3')

def backtest_simple(draws, warmup, blend_alpha, entropy_thresh, position_smooth=None):
    """Simple backtest with custom parameters"""
    # Temporarily modify current params
    orig_blend = p10['blend_alpha'] if 'blend_alpha' in dir(p10) else 0.4
    orig_entropy = p10.get('entropy_threshold', 0.08)

    # We'll use a modified version of predict_6nums with custom params

    # For simplicity, just test v10 baseline first
    cpt_data = _build_cpt(draws, warmup, 10)

    zu6_hit = 0
    zu6_total = 0

    for i in range(warmup, len(draws) - 1):
        result = pred_v10(draws, cpt_data, i)
        actual = draws[i]
        ctype = classify_type(actual)
        if ctype == 'zu6':
            zu6_total += 1
            if set(actual).issubset(result['top6']):
                zu6_hit += 1

    return zu6_hit / zu6_total * 100 if zu6_total > 0 else 0

# Load data
print("Loading data...")
draws = parse_file('pl3开奖历史.txt')
print(f"Total draws: {len(draws)}")

# Test v10 baseline
warmup = 300
base_rate = backtest_simple(draws, warmup, 0.4, 0.08)
print(f"\nv10 baseline (alpha=0.4): {base_rate:.2f}%")

# Now test v11 with various parameters
print("\n--- Parameter Search for v11 ---")

# Test different blend_alphas
alphas = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
print(f"\nTesting blend_alpha values:")
best_alpha = None
best_rate = 0
for alpha in alphas:
    # Temporarily adjust parameter
    import predictor_v11 as v11_mod
    original_alpha = v11_mod.CURRENT_PARAMS.get('blend_alpha', 0.4)
    v11_mod.CURRENT_PARAMS['blend_alpha'] = alpha

    # Need to rebuild cpt data each time since it uses current params
    cpt_data = v11_mod._build_cpt(draws, warmup, 10)

    zu6_hit = 0
    zu6_total = 0
    for i in range(warmup, len(draws) - 1):
        result = v11_mod.predict_6nums_v11(draws, cpt_data, i)
        actual = draws[i]
        if classify_type(actual) == 'zu6':
            zu6_total += 1
            if set(actual).issubset(result['top6']):
                zu6_hit += 1

    rate = zu6_hit / zu6_total * 100 if zu6_total > 0 else 0
    print(f"  alpha={alpha}: {rate:.2f}% ({zu6_hit}/{zu6_total})")

    if rate > best_rate:
        best_rate = rate
        best_alpha = alpha

    v11_mod.CURRENT_PARAMS['blend_alpha'] = original_alpha

print(f"\nBest alpha: {best_alpha} with rate {best_rate:.2f}%")

# Test position smoothing approach
print("\n--- Testing Position Smoothing ---")
smooth_patterns = [
    ([0, 0, 0.10, 0.20, 0.15, 0.05], "standard"),
    ([0, 0, 0.15, 0.25, 0.20, 0.10], "boost_middle"),
    ([0, 0, 0.25, 0.25, 0.20, 0.10], "strong_middle"),
    ([0, 0.05, 0.15, 0.15, 0.10, 0.05], "gentle"),
]

for smooth, name in smooth_patterns:
    import predictor_v11 as v11_mod
    v11_mod.CURRENT_PARAMS['position_smooth_range'] = smooth

    cpt_data = v11_mod._build_cpt(draws, warmup, 10)
    zu6_hit = 0
    zu6_total = 0
    for i in range(warmup, len(draws) - 1):
        result = v11_mod.predict_6nums_v11(draws, cpt_data, i)
        actual = draws[i]
        if classify_type(actual) == 'zu6':
            zu6_total += 1
            if set(actual).issubset(result['top6']):
                zu6_hit += 1

    rate = zu6_hit / zu6_total * 100 if zu6_total > 0 else 0
    print(f"  {name}: {rate:.2f}% ({zu6_hit}/{zu6_total})")

print("\nParameter search complete.")
