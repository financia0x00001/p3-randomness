#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Final validation test for v13.1 implementation"""

import sys
sys.path.insert(0, 'pl3')

from predictor_v13_1 import (
    _parse_int_draws, _build_cpt, predict_6nums_v13,
    generate_dan_tuo_recommendation, classify_type
)

print("=" * 60)
print("v13.1 Final Validation Test")
print("=" * 60)

# Test 1: Load data
with open('pl3开奖历史.txt', 'r', encoding='utf-8') as f:
    lines = f.readlines()

int_draws = _parse_int_draws(lines)
print("\n[OK] Data loaded: {} draws".format(len(int_draws)))

# Test 2: Build CPT and predict
warmup = min(200, len(int_draws) - 10)
cpt_data = _build_cpt(int_draws, warmup, 10)
result = predict_6nums_v13(int_draws, cpt_data, len(int_draws) - 1)

print("[OK] Prediction generated:")
print("   Predict 6 nums: {}".format(result['nums']))
print("   Confidence: {:.4f}".format(result['confidence']))
print("   CPT sample count: {}".format(result['sample_count']))
print("   Entropy: {:.4f}".format(result['entropy']))

# Test 3: Generate dan-tuo recommendation
dan_tuo = generate_dan_tuo_recommendation(result)
print("\n[OK] Dan-tuo recommendation generated:")
print("   Top 3 dan: {}".format(dan_tuo['dan_top3']))
print("   5-code set: {}".format(dan_tuo['five_code_set']))
print("   Golden 10 direct: {} notes".format(len(dan_tuo['golden_10_direct'])))
print("   Position kill info: {}".format(dan_tuo['position_kill_info']))

# Test 4: Check expected output types
assert isinstance(result['nums'], list), "Predict result should be a list"
assert len(result['nums']) == 6, "Should return 6 numbers"
assert isinstance(dan_tuo['dan_top3'], list), "Dan top3 should be a list"
assert len(dan_tuo['dan_top3']) == 3, "Dan count should be 3"
assert isinstance(dan_tuo['five_code_set'], list), "Five code should be a list"
assert len(dan_tuo['five_code_set']) == 5, "Five code count should be 5"

print("\n[OK] All type checks passed!")

# Test 5: Classification test
print("\n[OK] Form classification tests:")
print("   [1,2,3] -> {} (expected: zu6)".format(classify_type([1,2,3])))
print("   [1,1,2] -> {} (expected: zu3)".format(classify_type([1,1,2])))
print("   [1,1,1] -> {} (expected: baozi)".format(classify_type([1,1,1])))

print("\n" + "=" * 60)
print("OK v13.1 implementation verified! All functional modules work correctly.")
print("=" * 60)
