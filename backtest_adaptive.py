# -*- coding: utf-8 -*-
"""
backtest_adaptive.py — 自适应模型选择回测（方向4，预计算优化版）

核心思路：不固定单一模型，每次预测前用最近N期数据评估候选模型，
选最近表现最好的模型来预测下一期。

候选模型池（5个）：
1. v7频率 (20x0.5+50)
2. BS CPT warmup=200
3. BS CPT warmup=300
4. BS CPT warmup=1000
5. BS CPT warmup=2000

效率优化：预计算每个模型在每期的 top6 预测和是否组六全中(hit3)，
然后用滑动窗口累计命中数做自适应选择（O(n)）。

统计口径：
- 只有组六期且三码全在top6内才算hit3
- ROI = 组六复式6码40元/期 × 组六期数，中奖173元
"""
import sys, math
from pathlib import Path
from collections import Counter, defaultdict
sys.path.insert(0, str(Path(__file__).parent / 'pl3'))
sys.path.insert(0, str(Path(__file__).parent))
import predictor_v9 as bs_model
import predictor_v10 as v10


def parse_line(line):
    parts = line.strip().split()
    if len(parts) >= 5:
        try: return [int(parts[2]), int(parts[3]), int(parts[4])]
        except: return None
    return None


def classify_type(digits):
    c = Counter(digits)
    if c.most_common(1)[0][1] == 3: return 'baozi'
    elif c.most_common(1)[0][1] == 2: return 'zu3'
    return 'zu6'


def make_freq_predictor(ws=20, wl=50, ratio=0.5):
    def freq_predict(draws, i):
        scores = Counter()
        for rec in draws[i-ws:i] if i >= ws else draws[:i]:
            for d in rec: scores[d] += ratio
        for rec in draws[i-wl:i] if i >= wl else draws[:i]:
            for d in rec: scores[d] += 1.0
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return {'top6': set(d for d, _ in ranked[:6]),
                'confidence': ranked[0][1] if ranked else 1.0,
                'sample_count': 999}
    return freq_predict


def make_bs_predictor(warmup):
    def bs_predict(draws, i):
        cpt = bs_model._build_cpt(draws, warmup, 10)
        return bs_model._predict_from_cpt(cpt, draws, i)
    return bs_predict


def precompute_hit_flags(all_draws, predictors, start=100):
    """
    预计算每个模型在每期的 top6 和 hit3 标志

    Returns:
        names: list of model names
        hit3_flags: {model_idx: [bool]} 长度 = len(all_draws)，前start个为None
        predictions: {model_idx: [(top6set, confidence, sample_count)]}
    """
    n = len(all_draws)
    names = [name for name, _ in predictors]
    hit3_flags = {idx: [None] * n for idx in range(len(predictors))}
    predictions = {idx: [None] * n for idx in range(len(predictors))}

    for idx, (name, fn) in enumerate(predictors):
        print(f"  预计算: {name} ...")
        for i in range(start, n):
            if (i - start) % 3000 == 0 and i > start:
                print(f"    {i - start}/{n - start}")
            r = fn(all_draws, i)
            predictions[idx][i] = (r['top6'], r['confidence'], r['sample_count'])
            if classify_type(all_draws[i]) == 'zu6':
                actual = set(all_draws[i])
                hit3_flags[idx][i] = 1 if actual.issubset(r['top6']) else 0
            else:
                hit3_flags[idx][i] = 0
    return names, hit3_flags, predictions


def adaptive_select(names, hit3_flags, i, eval_window):
    """
    对第i期做自适应选择：统计最近eval_window期内每个模型的hit3总数，选最高的。
    Returns: best_model_idx
    """
    best_idx = 0
    best_hits = -1
    window_start = i - eval_window
    for idx in range(len(names)):
        hits = sum(1 for j in range(window_start, i)
                   if j >= 0 and hit3_flags[idx][j])
        if hits > best_hits:
            best_hits = hits
            best_idx = idx
    return best_idx


def compute_stats(all_draws, predictions, hit3_flags, chosen_fn, start=100, end=None,
                  conf_thresh=0, sample_thresh=0, k=6):
    """chosen_fn(i) 返回选中的模型idx"""
    if end is None: end = len(all_draws)
    zu6_hits = Counter()
    zu6_total = 0
    n_bets = 0
    for i in range(start, end):
        idx = chosen_fn(i)
        top6, conf, sample = predictions[idx][i]
        if top6 is None:
            continue
        if conf < conf_thresh or sample < sample_thresh:
            continue
        n_bets += 1
        actual_set = set(all_draws[i])
        matched = len(actual_set & top6)
        if classify_type(all_draws[i]) == 'zu6':
            zu6_total += 1
            zu6_hits[matched] += 1
        # 注意：不能用 hit3_flags（那是固定模型的结果），要重新统计
    cost = math.comb(k, 3) * 2
    invest = zu6_total * cost
    reward = zu6_hits[3] * 173
    profit = reward - invest
    roi = profit / invest * 100 if invest else float('nan')
    hr3 = zu6_hits[3] / zu6_total * 100 if zu6_total else float('nan')
    hr2 = zu6_hits[2] / zu6_total * 100 if zu6_total else float('nan')
    theor = math.comb(k, 3) / math.comb(10, 3)
    lift = (zu6_hits[3] / zu6_total) / theor if zu6_total else float('nan')
    return {'hit3': zu6_hits[3], 'hit2': zu6_hits[2], 'zu6_total': zu6_total,
            'hr3': hr3, 'hr2': hr2, 'lift': lift, 'roi': roi, 'profit': profit, 'n_bets': n_bets}


def main():
    filepath = r'D:\ai\p3yc\pl3开奖历史.txt'
    with open(filepath, 'r', encoding='utf-8') as f:
        all_draws = [parsed for line in f if (parsed := parse_line(line))]
    n = len(all_draws)
    print(f"有效开奖数: {n}, 回测期数: {n - 100}")

    predictors = [
        ('v7频率', make_freq_predictor(20, 50, 0.5)),
        ('BS CPT w=200', make_bs_predictor(200)),
        ('BS CPT w=300', make_bs_predictor(300)),
        ('BS CPT w=1000', make_bs_predictor(1000)),
        ('BS CPT w=2000', make_bs_predictor(2000)),
    ]
    names, hit3_flags, predictions = precompute_hit_flags(all_draws, predictors, start=100)
    print("\n预计算完成")

    # ============================
    # 0. 单模型基线
    # ============================
    print("\n" + "=" * 100)
    print("  0. 单模型基线 (全量回测)")
    print("=" * 100)
    print(f"\n{'模型':<16} | {'hit3率':>7} | {'lift':>6} | {'ROI':>8} | {'净利润':>9}")
    print("  " + "-" * 50)
    base_hr3 = {}
    for idx, name in enumerate(names):
        s = compute_stats(all_draws, predictions, hit3_flags, lambda i, idx=idx: idx,
                          start=300, end=n)
        base_hr3[name] = s['hr3']
        print(f"{name:<16} | {s['hr3']:>6.2f}% | {s['lift']:>5.2f}x | {s['roi']:>7.2f}% | {s['profit']:>+8,d}元")

    # ============================
    # 1. 自适应选择（不同 eval_window）
    # ============================
    print("\n" + "=" * 100)
    print("  1. 自适应选择 vs 固定BS CPT(300)")
    print("=" * 100)
    eval_windows = [30, 50, 100, 200, 300]
    print(f"\n{'eval_window':>12} | {'hit3率':>7} | {'lift':>6} | {'ROI':>8} | {'净利润':>9} | {'vs BS300':>9}")
    print("  " + "-" * 62)
    bs300_hr3 = base_hr3['BS CPT w=300']
    adaptive_results = {}

    for ew in eval_windows:
        chosen_counts = Counter()
        def make_chosen_fn(ew_val):
            def chosen_fn(i):
                idx = adaptive_select(names, hit3_flags, i, ew_val)
                chosen_counts[idx] += 1
                return idx
            return chosen_fn
        chosen_fn = make_chosen_fn(ew)
        s = compute_stats(all_draws, predictions, hit3_flags, chosen_fn, start=300, end=n)
        adaptive_results[ew] = s
        delta = s['hr3'] - bs300_hr3
        print(f"eval_window={ew:>4} | {s['hr3']:>6.2f}% | {s['lift']:>5.2f}x | {s['roi']:>7.2f}% | "
              f"{s['profit']:>+8,d}元 | {delta:>+8.2f}%")

    # ============================
    # 2. 模型选择分布（信号漂移检测）
    # ============================
    print("\n" + "=" * 100)
    print("  2. 自适应模型选择分布 (eval_window=100)")
    print("=" * 100)
    ew = 100
    chosen_counts = Counter()
    chosen_by_seg = [Counter() for _ in range(6)]
    nseg = 6
    for i in range(300, n):
        idx = adaptive_select(names, hit3_flags, i, ew)
        chosen_counts[idx] += 1
        seg = (i - 300) * nseg // (n - 300)
        chosen_by_seg[seg][idx] += 1

    print(f"\n  总体选择分布:")
    print(f"  {'模型':<16} | {'次数':>6} | {'占比':>6}")
    print("  " + "-" * 35)
    total = sum(chosen_counts.values())
    for idx, name in enumerate(names):
        cnt = chosen_counts.get(idx, 0)
        pct = cnt / total * 100 if total else 0
        bar = '#' * int(pct / 2)
        print(f"  {name:<16} | {cnt:>6d} | {pct:>5.1f}% {bar}")

    print(f"\n  随时间变化的模型选择:")
    seg_names = ['第1段', '第2段', '第3段', '第4段', '第5段', '第6段']
    header = f"  {'段':<6} | " + " | ".join(f"{name[:8]:>8}" for name in names)
    print(header)
    print("  " + "-" * len(header))
    for seg in range(nseg):
        row = f"  {seg_names[seg]:<6} | "
        seg_total = sum(chosen_by_seg[seg].values())
        for idx in range(len(names)):
            cnt = chosen_by_seg[seg].get(idx, 0)
            pct = cnt / seg_total * 100 if seg_total else 0
            row += f"{pct:>7.1f}% | "
        print(row)

    # ============================
    # 3. 自适应 + 置信度/样本过滤
    # ============================
    print("\n" + "=" * 100)
    print("  3. 自适应选择 + 过滤条件")
    print("=" * 100)
    print(f"\n{'eval_window':>12} | {'条件':<16} | {'hit3率':>7} | {'lift':>6} | {'ROI':>8} | {'投注数':>7} | {'净利润':>9}")
    print("  " + "-" * 72)

    for ew in [50, 100, 200]:
        for ct, st, label in [(0, 0, '无过滤'), (1.2, 0, 'conf>=1.2'),
                               (1.2, 20, 'c>=1.2 s>=20'), (1.2, 25, 'c>=1.2 s>=25')]:
            def make_chosen(ew_val):
                return lambda i: adaptive_select(names, hit3_flags, i, ew_val)
            s = compute_stats(all_draws, predictions, hit3_flags, make_chosen(ew),
                              start=300, end=n, conf_thresh=ct, sample_thresh=st)
            if s['zu6_total'] > 0:
                print(f"eval_window={ew:>4} | {label:<16} | {s['hr3']:>6.2f}% | {s['lift']:>5.2f}x | "
                      f"{s['roi']:>7.2f}% | {s['zu6_total']:>7d} | {s['profit']:>+8,d}元")

    # ============================
    # 4. 结论
    # ============================
    print("\n" + "=" * 100)
    print("  总结")
    print("=" * 100)
    best_ew = max(adaptive_results, key=lambda k: adaptive_results[k]['hr3'])
    best_s = adaptive_results[best_ew]
    print(f"\n  自适应最佳: eval_window={best_ew}, hit3率={best_s['hr3']:.2f}%")
    print(f"  BS CPT(300) 基线: {bs300_hr3:.2f}%")
    print(f"  提升: {best_s['hr3'] - bs300_hr3:+.2f}%")
    print(f"\n  关键观察：")
    print(f"  - 自适应是否能稳定超过所有单模型？")
    print(f"  - 模型选择是否随时间漂移（信号分布不均匀）？")
    print(f"  - 如果提升 < 0.5%，说明自适应选择没有价值，模型池内最优的就是固定用某个模型。")


if __name__ == '__main__':
    main()