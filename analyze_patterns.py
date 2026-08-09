#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Historical pattern analysis for v11 insights"""
import sys
sys.path.insert(0, 'pl3')
from collections import Counter, defaultdict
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

print(f'Loaded {len(draws)} draws')

# Analysis 1: Digit frequency correlation
print('\n--- Digit Frequency Analysis ---')
for recent_range in [10, 20, 30, 50]:
    recent_counts = Counter()
    for i in range(max(0, len(draws)-recent_range), len(draws)):
        for d in draws[i]:
            recent_counts[d] += 1

    matches = []
    for i in range(recent_range, len(draws)-1):
        next_draw = draws[i+1]
        top_digits = sorted(recent_counts.items(), key=lambda x: -x[1])[:3]
        matches.append(len(set(next_draw) & set(d for d, _ in top_digits)))

    avg_match = sum(matches)/len(matches) if matches else 0
    print(f'Last {recent_range} -> next match top-3 freq: avg={avg_match:.2f}/3')

# Pattern repetition
print('\n--- Last digit to next hundred pattern ---')
pattern_counts = defaultdict(int)
for i in range(len(draws)-2):
    p = (draws[i][2], draws[i+1][0])
    pattern_counts[p] += 1

top_patterns = sorted(pattern_counts.items(), key=lambda x: -x[1])[:10]
print(f'Top (last_digit->next_hundred): {top_patterns}')

# Digit gap analysis
print('\n--- Digit Gap Distribution ---')
digit_runs = defaultdict(list)
for i, d in enumerate(draws):
    for digit in d:
        digit_runs[digit].append(i)

for d in range(10):
    runs = digit_runs[d]
    if len(runs) > 2:
        gaps = [runs[i+1]-runs[i] for i in range(len(runs)-1)]
        avg_gap = sum(gaps)/len(gaps)
        print(f'Digit {d}: appears {len(runs)} times, avg gap={avg_gap:.1f}')

print('\nAnalysis complete')
