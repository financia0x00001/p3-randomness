import sys
sys.path.insert(0, 'pl3')
from predictor_v13_1 import _parse_int_draws, _build_cpt, predict_6nums_v13, classify_type

# Use only last 500 draws for quick test
with open('pl3开奖历史.txt', 'r', encoding='utf-8') as f:
    lines = f.readlines()

int_draws = _parse_int_draws(lines)[-500:]
print(f"测试数据量: {len(int_draws)} 期")

warmup = min(200, len(int_draws) - 10)
cpt_data = _build_cpt(int_draws, warmup, 10)

dan_hits = 0
dan_trials = 0
zu6_hits = 0
zu6_total = 0

for i in range(warmup, len(int_draws) - 1):
    result = predict_6nums_v13(int_draws, cpt_data, i)
    actual = int_draws[i]

    if set(result['nums'][:3]) & set(actual):
        dan_hits += 1
    dan_trials += 1

    ctype = classify_type(actual)
    if ctype == 'zu6':
        zu6_total += 1
        if set(actual).issubset(result['top6']):
            zu6_hits += 1

print(f"\n回测结果（{len(int_draws)-warmup-1} 期）:")
print(f"独胆命中率: {dan_hits}/{dan_trials} = {dan_hits/dan_trials*100:.2f}%")
print(f"组六命中率: {zu6_hits}/{zu6_total} = {zu6_hits/zu6_total*100:.2f}%")
