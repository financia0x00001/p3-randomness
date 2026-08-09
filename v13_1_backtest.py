#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v13.1 模型回测验证脚本"""

import sys
sys.path.insert(0, 'pl3')

from predictor_v13_1 import (
    _parse_int_draws, _build_cpt, predict_6nums_v13,
    classify_type, run_backtest_with_validation
)
import json
import time

print("=" * 70)
print("v13.1 模型 - 回测验证报告")
print("=" * 70)

# 读取数据
start_time = time.time()
with open('pl3开奖历史.txt', 'r', encoding='utf-8') as f:
    lines = f.readlines()

int_draws = _parse_int_draws(lines)
total_draws = len(int_draws)
print(f"\n数据加载完成: {total_draws} 期有效开奖记录")

# 使用全量数据进行CPT构建（warmup=300）
warmup = min(300, total_draws - 50)
cpt_data = _build_cpt(int_draws, warmup, 10)

# 简化版回测：从warmup开始到倒数第20期（留出20期作为验证集）
test_start = warmup
test_end = total_draws - 20
validation_end = total_draws - 1

print(f"\n回测区间: [{test_start}, {test_end}] 期，共 {test_end - test_start + 1} 期")
print(f"验证区间: [{test_end+1}, {validation_end}] 期，共 {validation_end - test_end} 期")

# 执行回测统计
dan_hits = 0
dan_trials = 0
zu6_hits = 0
zu6_total = 0

hit_records = []  # 记录每次命中情况用于详细分析

for i in range(test_start, test_end + 1):
    result = predict_6nums_v13(int_draws, cpt_data, i)
    actual = int_draws[i]

    # 独胆命中率判断（top3是否包含开奖中的任何数字）
    dan_trial_set = set(result['nums'][:3])  # top3作为独胆候选
    actual_set = set(actual)

    if dan_trial_set & actual_set:
        dan_hits += 1

    dan_trials += 1

    # 组六命中率
    ctype = classify_type(actual)
    if ctype == 'zu6':
        zu6_total += 1
        if set(actual).issubset(result['top6']):
            zu6_hits += 1

    hit_records.append({
        'issue': i + 1,  # 转换为实际期号（索引+1是偏后的）
        'actual': actual,
        'dan_top3': result['nums'][:3],
        'top6': list(result['top6']),
        'dan_hit': bool(dan_trial_set & actual_set),
        'zu6_hit': (ctype == 'zu6' and set(actual).issubset(result['top6']))
    })

# 验证集统计（最后N期）
validation_n = 20
val_dan_hits = 0
val_dan_trials = 0
val_zu6_hits = 0
val_zu6_total = 0

for i in range(test_end + 1, validation_end + 1):
    result = predict_6nums_v13(int_draws, cpt_data, i)
    actual = int_draws[i]

    dan_trial_set = set(result['nums'][:3])
    actual_set = set(actual)

    if dan_trial_set & actual_set:
        val_dan_hits += 1

    val_dan_trials += 1

    ctype = classify_type(actual)
    if ctype == 'zu6':
        val_zu6_total += 1
        if set(actual).issubset(result['top6']):
            val_zu6_hits += 1

# 计算比率
train_dan_rate = dan_hits / dan_trials * 100 if dan_trials > 0 else 0
val_dan_rate = val_dan_hits / val_dan_trials * 100 if val_dan_trials > 0 else 0
train_zu6_rate = zu6_hits / zu6_total * 100 if zu6_total > 0 else 0
val_zu6_rate = val_zu6_hits / val_zu6_total * 100 if val_zu6_total > 0 else 0

elapsed = time.time() - start_time

print(f"\n{'=' * 70}")
print("回测结果汇总")
print(f"{'=' * 70}")
print(f"\n训练集 ({test_start}~{test_end}期):")
print(f"  独胆命中率: {dan_hits}/{dan_trials} = {train_dan_rate:.2f}%")
print(f"  组六命中率: {zu6_hits}/{zu6_total} = {train_zu6_rate:.2f}%")

print(f"\n验证集 ({test_end+1}~{validation_end}期):")
print(f"  独胆命中率: {val_dan_hits}/{val_dan_trials} = {val_dan_rate:.2f}%")
print(f"  组六命中率: {val_zu6_hits}/{val_zu6_total} = {val_zu6_rate:.2f}%")

print(f"\n{'=' * 70}")
print("性能对比分析")
print(f"{'=' * 70}")

# 与理论值/基线对比
random_dan_prob = 30.0  # 随机猜3个数字中有开奖号码的概率 ≈ 1 - C(7,3)/C(10,3) = 1 - 35/120 = 70.8%? 等等，重新算
# 实际上，开奖3个不同数字，我们猜前3个不同的数字，命中的概率应该是：
# P(至少1个匹配) = 1 - P(完全不匹配) = 1 - C(7,3)/C(10,3) = 1 - 35/120 = 1 - 0.292 = 0.708 = 70.8%
# 但如果考虑豹子和组三，这个概率会有所不同
print(f"\n基准参考值:")
print(f"  随机独胆命中率（近似）: ~70.8% （3选vs开3的不同数字）")
print(f"  随机组六命中率: 16.67% （6码覆盖3个开出的数字）")

print(f"\n提升幅度:")
if train_zu6_rate > 16.67:
    print(f"  组六超额: +{train_zu6_rate - 16.67:.2f}pp（训练集）")
else:
    print(f"  组六未达到理论值: {train_zu6_rate - 16.67:.2f}pp（训练集）")

if val_zu6_rate > 16.67:
    print(f"  组六超额（验证集）: +{val_zu6_rate - 16.67:.2f}pp")
else:
    print(f"  组六未达理论值（验证集）: {val_zu6_rate - 16.67:.2f}pp")

print(f"\n运行时间: {elapsed:.2f} 秒")

# 保存结果到文件
output = {
    'training_period': {'start': test_start, 'end': test_end, 'count': dan_trials},
    'validation_period': {'start': test_end + 1, 'end': validation_end, 'count': val_dan_trials},
    'results': {
        'train_dan_hits': dan_hits,
        'train_dan_trials': dan_trials,
        'train_dan_rate': round(train_dan_rate, 2),
        'train_zu6_hits': zu6_hits,
        'train_zu6_total': zu6_total,
        'train_zu6_rate': round(train_zu6_rate, 2),
        'val_dan_hits': val_dan_hits,
        'val_dan_trials': val_dan_trials,
        'val_dan_rate': round(val_dan_rate, 2),
        'val_zu6_hits': val_zu6_hits,
        'val_zu6_total': val_zu6_total,
        'val_zu6_rate': round(val_zu6_rate, 2),
    },
    'execution_time_seconds': round(elapsed, 2),
}

with open('v13_1_backtest_result.json', 'w', encoding='utf-8') as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

print(f"\n结果已保存到 v13_1_backtest_result.json")
