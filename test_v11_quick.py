#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Quick test of v11 enhancement effect"""
import sys
sys.path.insert(0, 'pl3')
from predictor_v11 import predict_6nums_v11, _build_cpt
from predictor_v10 import predict_6nums as pred_v10
from collections import Counter
import math

with open('pl3开奖历史.txt', 'r', encoding='utf-8') as f:
    lines = f.readlines()

draws = []
for line in lines:
    parts = line.strip().split()
    if len(parts) >= 5:
        try:
            draws.append([int(parts[2]), int(parts[3]), int(parts[4])])
        except: pass

print(f'Total draws: {len(draws)}')

warmup = 300
cpt_v11 = _build_cpt(draws, warmup, 10)
cpt_v10 = _build_cpt(draws, warmup, 10)

start = max(warmup, len(draws) - 200)
v10_hits = 0; v10_total = 0
v11_hits = 0; v11_total = 0
enhanced_count = 0; enhanced_hits = 0
non_enhanced_count = 0; non_enhanced_hits = 0

for i in range(start, len(draws) - 1):
    r10 = pred_v10(draws, cpt_v10, i)
    actual = draws[i]
    c = Counter(actual)
    counts = sorted(c.values(), reverse=True)
    ctype = 'baozi' if counts[0]==3 else ('zu3' if counts[0]==2 else 'zu6')

    is_zu6 = (ctype == 'zu6')
    if is_zu6:
        v10_total += 1
        if set(actual).issubset(r10['top6']):
            v10_hits += 1

    r11 = predict_6nums_v11(draws, cpt_v11, i)

    if is_zu6:
        v11_total += 1
        if set(actual).issubset(r11['top6']):
            v11_hits += 1

    entropy = r11['entropy']
    if entropy > 2.8:
        enhanced_count += 1
        if set(actual).issubset(r11['top6']):
            enhanced_hits += 1
    else:
        non_enhanced_count += 1
        if set(actual).issubset(r11['top6']):
            non_enhanced_hits += 1

print(f'\nLast {len(draws)-start} periods:')
print(f'v10: {v10_hits}/{v10_total} = {v10_hits/v10_total*100:.2f}%')
print(f'v11: {v11_hits}/{v11_total} = {v11_hits/v11_total*100:.2f}%')
print(f'v11 enhanced (>2.8): {enhanced_hits}/{enhanced_count} = {enhanced_hits/enhanced_count*100:.2f}%')
print(f'v11 normal (<=2.8): {non_enhanced_hits}/{non_enhanced_count} = {non_enhanced_hits/non_enhanced_count*100:.2f}%')
