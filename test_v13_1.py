#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Test script for predictor_v13_1"""

import sys
sys.path.insert(0, 'pl3')
from predictor_v13_1 import (
    _parse_int_draws, _build_cpt, predict_6nums_v13,
    classify_type, generate_dan_tuo_recommendation,
    _bs_pat
)

print("=== Testing v13.1 Core Functions ===")

# Test 1: Basic parsing
test_lines = [
    "2026201 2024-07-30 8 6 2 1234567 890",
    "2026202 2024-07-31 1 2 3 2345678 901"
]
int_draws = _parse_int_draws(test_lines)
print(f"Test 1 - Parse: {int_draws}")
assert len(int_draws) == 2
assert int_draws[0] == [8, 6, 2]
print("  PASSED")

# Test 2: CPT build and predict with short data
cpt = _build_cpt(int_draws, 2, 2)
result = predict_6nums_v13(int_draws, cpt, 1)
print(f"Test 2 - Predict: 6={result['nums']}, conf={result['confidence']:.4f}")
assert len(result['nums']) == 6
print("  PASSED")

# Test 3: Classification
print(f"Test 3 - Classify: {classify_type([1,2,3])} (zu6), {classify_type([1,1,2])} (zu3), {classify_type([1,1,1])} (baozi)")
assert classify_type([1,2,3]) == 'zu6'
assert classify_type([1,1,2]) == 'zu3'
assert classify_type([1,1,1]) == 'baozi'
print("  PASSED")

# Test 4: Generate dan-tuo recommendation with real data
print("\nTest 4 - Full prediction on actual data...")
try:
    with open('pl3开奖历史.txt', 'r', encoding='utf-8') as f:
        lines = f.readlines()
    int_draws = _parse_int_draws(lines)

    if len(int_draws) > 100:
        warmup = min(300, len(int_draws) - 10)
        cpt = _build_cpt(int_draws, warmup, 10)
        result = predict_6nums_v13(int_draws, cpt, len(int_draws) - 1)

        dan_tuo = generate_dan_tuo_recommendation(result)
        print(f"  Dan top3: {dan_tuo['dan_top3']}")
        print(f"  Five code: {dan_tuo['five_code_set']}")
        print(f"  Golden 10 count: {len(dan_tuo['golden_10_direct'])}")
        assert len(dan_tuo['dan_top3']) == 3
        assert len(dan_tuo['five_code_set']) == 5
        assert len(dan_tuo['golden_10_direct']) >= 10
        print("  PASSED")
    else:
        print("  SKIPPED - insufficient data")
except Exception as e:
    print(f"  FAILED: {e}")
    import traceback
    traceback.print_exc()

print("\n=== All tests completed ===")
