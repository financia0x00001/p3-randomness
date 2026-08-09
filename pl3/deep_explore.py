# -*- coding: utf-8 -*-
"""
v10 深入挖掘：置信度 × 样本数 × 遗漏/频率/熵 组合过滤
目标：找“组六三码全中”有统计提升的子集
"""
import sys, math
from collections import defaultdict, Counter

sys.path.insert(0, 'pl3')
from predictor_v10 import _build_cpt, predict_6nums, CURRENT_PARAMS, classify_type


def zscore(rate_pct, n, p_null=16.67):
    """Approx Z for binomial proportion vs null p=1/6"""
    if n < 5:
        return None
    p0 = p_null / 100.0
    se = math.sqrt(p0 * (1 - p0) / n)
    if se == 0:
        return None
    return (rate_pct / 100.0 - p0) / se


with open('pl3开奖历史.txt', 'r', encoding='utf-8') as f:
    raw_lines = f.readlines()

issues, draws = [], []
for line in raw_lines:
    p = line.strip().split()
    if len(p) < 5:
        continue
    try:
        issues.append(int(p[0]))
        draws.append([int(p[2]), int(p[3]), int(p[4])])
    except ValueError:
        pass

warmup = CURRENT_PARAMS['warmup']
N = len(draws)
print(f"数据: {issues[0]}-{issues[-1]}, N={N}, warmup={warmup}")
print("=" * 95)

# --- Build rich rolling-backtest records ---
records = []
for i in range(warmup, N - 1):
    prefix = draws[:i + 1]
    cpt = _build_cpt(prefix, warmup, CURRENT_PARAMS['fallback_threshold'])
    pred = predict_6nums(prefix, cpt, i)
    top6 = set(pred['nums'])
    actual = draws[i + 1]
    typ = classify_type(actual)
    is_zu6 = (typ == 'zu6')
    full = is_zu6 and all(d in top6 for d in actual)

    # Omission per digit at prediction time
    omit_last = {}
    for d in range(10):
        j = i
        while j >= 0 and d not in prefix[j]:
            j -= 1
        omit_last[d] = i - j

    # Recent frequencies
    freq10 = Counter()
    for x in prefix[-10:]:
        for d in x:
            freq10[d] += 1
    freq20 = Counter()
    for x in prefix[-20:]:
        for d in x:
            freq20[d] += 1

    top6_omit = sum(omit_last[d] for d in top6) / 6
    top6_freq10 = sum(freq10.get(d, 0) for d in top6) / 6

    records.append({
        'issue': issues[i + 1],
        'conf': pred['confidence'],
        'sample': pred['sample_count'],
        'top6': top6,
        'actual': actual,
        'is_zu6': is_zu6,
        'full': full,
        'omit_avg': top6_omit,
        'freq10_avg': top6_freq10,
        'entropy': pred['entropy'],
        'zu_liu_rate': pred['zu_liu_rate'],
        'blend': pred['blend_weight'],
    })

print(f"总预测次数: {len(records)}")

# =========================================
# 1. 置信度 × CPT样本数 二维网格
# =========================================
print("\n" + "=" * 95)
print("1️⃣ 置信度 × CPT样本数 网格（组六条件下三码全中率）")
print("-" * 95)

best_grid = []
conf_thresholds = [1.0, 1.2, 1.5, 1.8, 2.0, 2.3, 2.5, 2.7, 3.0, 3.2]
sample_thresholds = [0, 5, 8, 10, 15, 20, 25, 30, 40, 50]

for ct in conf_thresholds:
    for st in sample_thresholds:
        rows = [r for r in records if r['conf'] >= ct and r['sample'] >= st]
        if not rows:
            continue
        zc = sum(1 for r in rows if r['is_zu6'])
        f = sum(1 for r in rows if r['full'])
        if zc < 10:
            continue
        rate = f / zc * 100
        z = zscore(rate, zc)
        exp50 = (f / len(rows)) * 50
        best_grid.append((z, rate, f, zc, len(rows), ct, st, exp50))

best_grid.sort(key=lambda x: (-x[0], -x[2]))
show = [b for b in best_grid if abs(b[0]) > 0.6][:20]
for z, rate, f, zc, n, ct, st, exp50 in show:
    marker = "⭐" if z is not None and z > 1.96 else ("⚠" if z is not None and z > 1.5 else "")
    print(f"conf≥{ct:.1f}, sample≥{st:>3} | N={n:>5} | zu6={zc:>4} | full={f:>3} | "
          f"{rate:>7.2f}% | Z={z:>6.2f}{marker} | 50期≈{exp50:.1f}")

# =========================================
# 2. 单特征阈值
# =========================================
print("\n" + "=" * 95)
print("2️⃣ 单特征阈值扫描")
print("-" * 95)

feature_sets = {
    'A. 平均遗漏值 omit_avg': [
        (0, 3, "≤3期"), (3, 6, "3-6期"), (6, 9, "6-9期"),
        (9, 12, "9-12期"), (12, 999, "≥12期")],
    'B. 近10期频率 freq10_avg': [
        (0, 2, "低频≤2"), (2, 4, "2-4"), (4, 6, "4-6"),
        (6, 8, "6-8"), (8, 999, "高频≥8")],
    'C. CPT熵 entropy': [
        (0, 2.5, "低熵"), (2.5, 2.8, "2.5-2.8"),
        (2.8, 3.0, "2.8-3.0"), (3.0, 3.32, "高熵")],
}

for fname, intervals in feature_sets.items():
    print(f"\n【{fname}】")
    for lo, hi, label in intervals:
        if fname.startswith('A.'):
            rows = [r for r in records if lo <= r['omit_avg'] < hi]
        elif fname.startswith('B.'):
            rows = [r for r in records if lo <= r['freq10_avg'] < hi]
        else:
            rows = [r for r in records if lo <= r['entropy'] < hi]
        zc = sum(1 for r in rows if r['is_zu6'])
        f = sum(1 for r in rows if r['full'])
        if zc < 10:
            print(f"  {label:>8}: 组六N不足({zc})")
            continue
        rate = f / zc * 100
        z = zscore(rate, zc)
        exp50 = (f / max(len(rows), 1)) * 50
        marker = "⭐" if z is not None and z > 1.96 else ("⚠" if z is not None and z > 1.5 else "")
        print(f"  {label:>8}: 总N={len(rows):>4}, 组六={zc:>4}, 全中={f:>3}, "
              f"{rate:>7.2f}%, Z={z:>6.2f}{marker}, 50期≈{exp50:.1f}")

# D. 内部zu6预估概率
print("\n【D. v10 内部 zu6_rate 预估】")
for th in [0.14, 0.16, 0.18, 0.20, 0.22]:
    rows = [r for r in records if r['zu_liu_rate'] >= th]
    zc = sum(1 for r in rows if r['is_zu6'])
    f = sum(1 for r in rows if r['full'])
    if not rows or zc < 10:
        print(f"  ≥{th:.2f}: 无/少样本 (zu6={zc})")
        continue
    rate = f / zc * 100
    z = zscore(rate, zc)
    exp50 = (f / len(rows)) * 50
    marker = "⭐" if z is not None and z > 1.96 else ("⚠" if z is not None and z > 1.5 else "")
    print(f"  ≥{th:.2f}: 总N={len(rows):>4}, 组六={zc:>4}, 全中={f:>3}, "
          f"{rate:>7.2f}%, Z={z:>6.2f}{marker}, 50期≈{exp50:.1f}")

# =========================================
# 3. 组合过滤方案
# =========================================
print("\n" + "=" * 95)
print("3️⃣ 组合过滤方案")
print("-" * 95)

combos = [
    ("基础v9规则", lambda r: r['sample'] >= 5 and r['conf'] >= 1.5),
    ("conf≥3 + omit≤8", lambda r: r['conf'] >= 3.0 and r['omit_avg'] <= 8),
    ("conf≥2.5 + omit≥9", lambda r: r['conf'] >= 2.5 and r['omit_avg'] >= 9),
    ("conf≥2 + freq10 2-6", lambda r: r['conf'] >= 2.0 and 2 <= r['freq10_avg'] <= 6),
    ("conf≥3 + freq10≤4", lambda r: r['conf'] >= 3.0 and r['freq10_avg'] <= 4),
    ("omit≤3 + freq10≤4", lambda r: r['omit_avg'] <= 3 and r['freq10_avg'] <= 4),
    ("omit≥9 + freq10≤3", lambda r: r['omit_avg'] >= 9 and r['freq10_avg'] <= 3),
    ("高置信+低熵", lambda r: r['conf'] >= 2.5 and r['entropy'] <= 2.6),
    ("中置信+高熵(v7主导)", lambda r: 1.5 <= r['conf'] < 2.5 and r['entropy'] >= 3.0),
    ("三重A: conf≥2.5+sample≥10+omit≤8", lambda r: r['conf'] >= 2.5 and r['sample'] >= 10 and r['omit_avg'] <= 8),
    ("三重B: conf≥2+sample≥15+freq10 2-5", lambda r: r['conf'] >= 2.0 and r['sample'] >= 15 and 2 <= r['freq10_avg'] <= 5),
    ("三重C: conf≥3+omit 6-12", lambda r: r['conf'] >= 3.0 and 6 <= r['omit_avg'] <= 12),
    ("大样本+高置信+低频", lambda r: r['sample'] >= 30 and r['conf'] >= 2.5 and r['freq10_avg'] <= 4),
    ("低熵+高omit+中高置信", lambda r: r['entropy'] <= 2.5 and r['omit_avg'] >= 6 and r['conf'] >= 2.0),
    ("v10自身高估概率型A", lambda r: r['zu_liu_rate'] >= 0.18 and r['conf'] >= 2.0),
    ("v10自身高估概率型B", lambda r: r['zu_liu_rate'] >= 0.20 and r['conf'] >= 1.5),
    ("保守精选型", lambda r: r['conf'] >= 3.0 and r['sample'] >= 10 and r['omit_avg'] <= 10 and r['freq10_avg'] >= 1),
]

print(f"\n{'方案':>30} | {'总N':>5} | {'组六N':>5} | {'全中':>4} | {'全中/组六':>9} | {'Z分数':>7} | {'每50期期望'}")
print("-" * 95)

combo_results = []
for name, fn in combos:
    rows = [r for r in records if fn(r)]
    if not rows:
        print(f"{name:>30} | 无样本")
        continue
    zc = sum(1 for r in rows if r['is_zu6'])
    f = sum(1 for r in rows if r['full'])
    if zc < 10:
        print(f"{name:>30} | {len(rows):>5} | {zc:>5} | {f:>4} | 样本不足")
        continue
    rate = f / zc * 100
    z = zscore(rate, zc)
    exp50 = (f / len(rows)) * 50
    marker = "⭐" if z is not None and z > 1.96 else ("⚠" if z is not None and z > 1.5 else "")
    combo_results.append((z, rate, f, zc, len(rows), name, exp50, fn))
    print(f"{name:>30} | {len(rows):>5} | {zc:>5} | {f:>4} | {rate:>8.2f}% | {z:>6.2f}{marker} | {exp50:>8.1f}")

# =========================================
# 4. Top 5
# =========================================
print("\n" + "=" * 95)
print("📊 TOP 5 最优组合（按 Z 分数排序）")
print("=" * 95)

combo_results.sort(key=lambda x: -x[0])
for rank, (z, rate, f, zc, n, name, exp50, fn) in enumerate(combo_results[:5], 1):
    marker = "⭐ 显著" if z is not None and z > 1.96 else ("⚠ 边缘" if z is not None and z > 1.5 else "")
    print(f"#{rank} {name}")
    print(f"   全中/组六: {rate:.2f}% (Z={z:.2f}{marker}), 全中/总预测: {f/n*100:.2f}%, "
          f"每50期期望约 {exp50:.1f} 期")

# =========================================
# 5. 年度稳定性
# =========================================
if combo_results:
    top_name = combo_results[0][5]
    top_fn = combo_results[0][7]
    print(f"\n{'='*95}")
    print(f"4️⃣ 稳定性检查：最佳方案「{top_name}」按年度滚动")
    print("-" * 95)

    annual = defaultdict(list)
    for r in records:
        if top_fn(r):
            year = str(r['issue'])[:4]
            annual[year].append(r)

    for year in sorted(annual.keys()):
        rows = annual[year]
        zc = sum(1 for r in rows if r['is_zu6'])
        f = sum(1 for r in rows if r['full'])
        rate = f / max(zc, 1) * 100
        print(f"  {year}: N={len(rows)}, 组六={zc}, 全中={f}, 全中/组六={rate:.2f}%")

print(f"\n{'='*95}")
print("✅ 探索完毕")
