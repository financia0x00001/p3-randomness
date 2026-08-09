# -*- coding: utf-8 -*-
"""
backtest_warmup.py — 验证 BS CPT warmup=1000 是否真的最优

目标：
1. 扫描更细的 warmup 网格，找真实最优
2. 公平对比（统一 start，避免起始点偏差）
3. 分段稳定性验证（warmup=1000 是否所有时间段都稳定）
4. walk-forward: 用 warmup=1000 对比 warmup=300
5. 结合 v10 融合（CPT+v7频率）看 warmup 是否同样重要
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


def compute_stats(all_draws, predict_fn, k=6, start=100, end=None, conf_thresh=0, sample_thresh=0):
    if end is None: end = len(all_draws)
    zu6_hits = Counter()
    zu6_total = 0
    for i in range(start, end):
        result = predict_fn(all_draws, i)
        if result['confidence'] < conf_thresh or result['sample_count'] < sample_thresh:
            continue
        actual_set = set(all_draws[i])
        matched = len(actual_set & result['top6'])
        if classify_type(all_draws[i]) == 'zu6':
            zu6_total += 1
            zu6_hits[matched] += 1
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
            'hr3': hr3, 'hr2': hr2, 'lift': lift, 'roi': roi, 'profit': profit}


def make_bs_predictor(warmup):
    def bs_predict(draws, i):
        cpt = bs_model._build_cpt(draws, warmup, 10)
        return bs_model._predict_from_cpt(cpt, draws, i)
    return bs_predict


def make_v10_predictor(warmup):
    """v10融合模型，指定warmup"""
    def v10_predict(draws, i):
        cpt = v10._build_cpt(draws, warmup, v10.CURRENT_PARAMS['fallback_threshold'])
        return v10.predict_6nums(draws, cpt, i)
    return v10_predict


def main():
    filepath = r'D:\ai\p3yc\pl3开奖历史.txt'
    with open(filepath, 'r', encoding='utf-8') as f:
        all_draws = [parsed for line in f if (parsed := parse_line(line))]
    n = len(all_draws)
    print(f"有效开奖数: {n}, 回测期数: {n - 100}")

    # 统一start，保证公平
    START = 2100  # 大于最大warmup(2000)+10，确保所有warmup都有足够历史

    # ============================
    # 1. 细粒 warmup 扫描 (BS CPT)
    # ============================
    print("\n" + "=" * 100)
    print("  1. BS CPT warmup 细扫描 (统一 start=2100)")
    print("=" * 100)
    warmups = [300, 400, 500, 600, 750, 800, 900, 1000, 1100, 1200, 1500, 2000]
    print(f"\n{'warmup':>8} | {'hit3率':>7} | {'lift':>6} | {'ROI':>8} | {'净利润':>9}")
    print("  " + "-" * 45)
    results = {}
    for w in warmups:
        s = compute_stats(all_draws, make_bs_predictor(w), start=START)
        results[w] = s
        marker = ' <-- 候选最优' if s['hr3'] == max(
            results.get(x, {'hr3': -1})['hr3'] for x in warmups if x <= w) else ''
        print(f"warmup={w:>4} | {s['hr3']:>6.2f}% | {s['lift']:>5.2f}x | {s['roi']:>7.2f}% | "
              f"{s['profit']:>+8,d}元{marker}")

    best_w = max(results, key=lambda w: results[w]['hr3'])
    print(f"\n  最优 warmup: {best_w} (hit3率 {results[best_w]['hr3']:.2f}%)")

    # ============================
    # 2. 分段稳定性: warmup=300 vs 1000 (vs 最优)
    # ============================
    print("\n" + "=" * 100)
    print(f"  2. 分段稳定性对比 (warmup=300 vs {best_w} vs 1000)")
    print("=" * 100)
    nseg = 6
    seg_names = ['第1段', '第2段', '第3段', '第4段', '第5段', '第6段']
    seg_size = (n - START) // nseg
    print(f"\n{'段':<8} | {'w=300':>8} | {'w=1000':>8} | {'w='+str(best_w):>10} | "
          f"{'300 vs 1000':>11}")
    print("  " + "-" * 50)
    for seg in range(nseg):
        s = START + seg * seg_size
        e = START + (seg + 1) * seg_size if seg < nseg - 1 else n
        s300 = compute_stats(all_draws, make_bs_predictor(300), start=s, end=e)
        s1000 = compute_stats(all_draws, make_bs_predictor(1000), start=s, end=e)
        sbest = compute_stats(all_draws, make_bs_predictor(best_w), start=s, end=e)
        delta = s1000['hr3'] - s300['hr3']
        print(f"{seg_names[seg]:<8} | {s300['hr3']:>7.2f}% | {s1000['hr3']:>7.2f}% | "
              f"{sbest['hr3']:>9.2f}% | {delta:>+10.2f}%")

    # ============================
    # 3. v10融合 的 warmup 影响
    # ============================
    print("\n" + "=" * 100)
    print("  3. v10融合模型 warmup 扫描")
    print("=" * 100)
    print(f"\n{'warmup':>8} | {'hit3率':>7} | {'lift':>6} | {'ROI':>8} | {'净利润':>9}")
    print("  " + "-" * 45)
    for w in [300, 500, 1000, 2000]:
        s = compute_stats(all_draws, make_v10_predictor(w), start=START)
        print(f"warmup={w:>4} | {s['hr3']:>6.2f}% | {s['lift']:>5.2f}x | {s['roi']:>7.2f}% | "
              f"{s['profit']:>+8,d}元")

    # ============================
    # 4. 加入置信度过滤后的最优warmup
    # ============================
    print("\n" + "=" * 100)
    print("  4. warmup=1000 + 置信度/样本过滤")
    print("=" * 100)
    print(f"\n{'条件':<16} | {'hit3率':>7} | {'lift':>6} | {'ROI':>8} | {'投注数':>7} | {'净利润':>9}")
    print("  " + "-" * 60)
    for ct, st, label in [(0, 0, '无过滤'), (1.2, 0, 'conf>=1.2'), (1.2, 20, 'c>=1.2 s>=20'),
                           (1.2, 25, 'c>=1.2 s>=25'), (1.5, 0, 'conf>=1.5'), (1.5, 25, 'c>=1.5 s>=25')]:
        s = compute_stats(all_draws, make_bs_predictor(1000), start=START,
                          conf_thresh=ct, sample_thresh=st)
        if s['zu6_total'] > 0:
            print(f"{label:<16} | {s['hr3']:>6.2f}% | {s['lift']:>5.2f}x | {s['roi']:>7.2f}% | "
                  f"{s['zu6_total']:>7d} | {s['profit']:>+8,d}元")

    # 对比 warmup=300 + 同样过滤
    print("\n  warmup=300 对照:")
    for ct, st, label in [(1.2, 25, 'c>=1.2 s>=25')]:
        s = compute_stats(all_draws, make_bs_predictor(300), start=START,
                          conf_thresh=ct, sample_thresh=st)
        print(f"  {label:<16} | {s['hr3']:>6.2f}% | {s['lift']:>5.2f}x | {s['roi']:>7.2f}% | "
              f"{s['zu6_total']:>7d} | {s['profit']:>+8,d}元")

    # ============================
    # 5. 结论
    # ============================
    print("\n" + "=" * 100)
    print("  结论")
    print("=" * 100)
    print(f"\n  1. warmup 扫描最优值: {best_w}, hit3率={results[best_w]['hr3']:.2f}%")
    print(f"  2. warmup=1000 对比 warmup=300 (分段): 需看上方数据")
    print(f"  3. 如果 warmup=1000 在多数分段优于 warmup=300，则推荐把默认 warmup 改为 1000")


if __name__ == '__main__':
    main()