# -*- coding: utf-8 -*-
"""
backtest_oe.py — OE CPT 完整回测验证（简化版）

对比5个模型：
1. v7频率 (基线)
2. BS CPT (v9, 基线)
3. OE CPT (新模型)
4. BS+OE 投票集成
5. BS+OE+v7 三合一
"""
import sys, math
from pathlib import Path
from collections import Counter, defaultdict
sys.path.insert(0, str(Path(__file__).parent / 'pl3'))
sys.path.insert(0, str(Path(__file__).parent))
import predictor_v9 as bs_model
import predictor_oe as oe_model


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


def compute_stats(all_draws, predict_fn, k=6, conf_thresh=0, sample_thresh=0, start=100, end=None):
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


def freq_predict(draws, i):
    scores = Counter()
    ws, wl, ratio = 20, 50, 0.5
    for rec in draws[i-ws:i] if i >= ws else draws[:i]:
        for d in rec: scores[d] += ratio
    for rec in draws[i-wl:i] if i >= wl else draws[:i]:
        for d in rec: scores[d] += 1.0
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return {'top6': set(d for d, _ in ranked[:6]), 'confidence': ranked[0][1] if ranked else 1.0, 'sample_count': 999}


def bs_predict(draws, i):
    cpt = bs_model._build_cpt(draws, 300, 10)
    return bs_model._predict_from_cpt(cpt, draws, i)


def oe_predict(draws, i):
    cpt = oe_model._build_cpt(draws, 300, 10)
    return oe_model._predict_from_cpt(cpt, draws, i)


def vote_predict(draws, i):
    cpt_bs = bs_model._build_cpt(draws, 300, 10)
    r_bs = bs_model._predict_from_cpt(cpt_bs, draws, i)
    cpt_oe = oe_model._build_cpt(draws, 300, 10)
    r_oe = oe_model._predict_from_cpt(cpt_oe, draws, i)
    combined = Counter()
    for d in range(10):
        combined[d] = r_bs['probs'].get(d, 0) + r_oe['probs'].get(d, 0)
    ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)
    return {'top6': set(d for d, _ in ranked[:6]), 'confidence': ranked[0][1] if ranked else 1.0,
            'sample_count': r_bs['sample_count']}


def vote3_predict(draws, i):
    cpt_bs = bs_model._build_cpt(draws, 300, 10)
    r_bs = bs_model._predict_from_cpt(cpt_bs, draws, i)
    cpt_oe = oe_model._build_cpt(draws, 300, 10)
    r_oe = oe_model._predict_from_cpt(cpt_oe, draws, i)
    scores = Counter()
    ws, wl, ratio = 20, 50, 0.5
    for rec in draws[i-ws:i] if i >= ws else draws[:i]:
        for d in rec: scores[d] += ratio
    for rec in draws[i-wl:i] if i >= wl else draws[:i]:
        for d in rec: scores[d] += 1.0
    combined = Counter()
    for d in range(10):
        combined[d] = r_bs['probs'].get(d, 0) + r_oe['probs'].get(d, 0) + scores.get(d, 0)
    ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)
    return {'top6': set(d for d, _ in ranked[:6]), 'confidence': ranked[0][1] if ranked else 1.0,
            'sample_count': r_bs['sample_count']}


def main():
    filepath = r'D:\ai\p3yc\pl3开奖历史.txt'
    with open(filepath, 'r', encoding='utf-8') as f:
        all_draws = [parsed for line in f if (parsed := parse_line(line))]
    n = len(all_draws)
    print(f"有效开奖数: {n}, 回测期数: {n - 100}")

    models = [('v7频率', freq_predict), ('BS CPT', bs_predict), ('OE CPT', oe_predict),
              ('BS+OE投票', vote_predict), ('BS+OE+频率', vote3_predict)]

    # 1. 全量对比
    print("\n" + "=" * 100)
    print("  1. 全量对比 (无过滤)")
    print("=" * 100)
    print(f"\n{'模型':<18} | {'hit3率':>7} | {'hit2率':>7} | {'hit2+hit3':>9} | "
          f"{'lift':>6} | {'ROI':>8} | {'净利润':>9}")
    print("  " + "-" * 70)
    results = {}
    for name, fn in models:
        s = compute_stats(all_draws, fn)
        results[name] = s
        print(f"{name:<18} | {s['hr3']:>6.2f}% | {s['hr2']:>6.2f}% | "
              f"{(s['hit3']+s['hit2'])/s['zu6_total']*100:>7.2f}% | {s['lift']:>5.2f}x | "
              f"{s['roi']:>7.2f}% | {s['profit']:>+8,d}元")

    # 2. 分段稳定性
    print("\n" + "=" * 100)
    print("  2. 分段稳定性 (BS CPT vs OE CPT)")
    print("=" * 100)
    nseg = 6
    seg_names = ['第1段', '第2段', '第3段', '第4段', '第5段', '第6段']
    print(f"\n{'段':<8} | {f'BS hit3率':>9} | {f'BS lift':>7} | {f'OE hit3率':>9} | "
          f"{f'OE lift':>7} | {f'差值':>8} | {f'BS+OE lift':>10}")
    print("  " + "-" * 65)
    seg_size = (n - 100) // nseg
    for seg in range(nseg):
        s = 100 + seg * seg_size
        e = 100 + (seg + 1) * seg_size if seg < nseg - 1 else n
        s_bs = compute_stats(all_draws, bs_predict, start=s, end=e)
        s_oe = compute_stats(all_draws, oe_predict, start=s, end=e)
        s_v = compute_stats(all_draws, vote_predict, start=s, end=e)
        delta = s_oe['hr3'] - s_bs['hr3']
        print(f"{seg_names[seg]:<8} | {s_bs['hr3']:>8.2f}% | {s_bs['lift']:>6.2f}x | "
              f"{s_oe['hr3']:>8.2f}% | {s_oe['lift']:>6.2f}x | {delta:>+7.2f}% | {s_v['lift']:>9.2f}x")

    # 3. warmup 扫描
    print("\n" + "=" * 100)
    print("  3. warmup 扫描")
    print("=" * 100)
    print(f"\n{'warmup':>8} | {'BS hit3率':>10} | {'BS lift':>7} | {'OE hit3率':>10} | "
          f"{'OE lift':>7} | {'OE-BS':>8}")
    print("  " + "-" * 55)
    for warmup in [100, 200, 300, 500, 1000, 2000, 5000]:
        def make_bs(w):
            return lambda d, i: bs_model._predict_from_cpt(bs_model._build_cpt(d, w, 10), d, i)
        def make_oe(w):
            return lambda d, i: oe_model._predict_from_cpt(oe_model._build_cpt(d, w, 10), d, i)
        s_bs = compute_stats(all_draws, make_bs(warmup), start=warmup + 10)
        s_oe = compute_stats(all_draws, make_oe(warmup), start=warmup + 10)
        delta = s_oe['hr3'] - s_bs['hr3']
        print(f"warmup={warmup:>4} | {s_bs['hr3']:>9.2f}% | {s_bs['lift']:>6.2f}x | "
              f"{s_oe['hr3']:>9.2f}% | {s_oe['lift']:>6.2f}x | {delta:>+7.2f}%")

    # 4. 置信度过滤
    print("\n" + "=" * 100)
    print("  4. 置信度过滤 (BS CPT vs OE CPT)")
    print("=" * 100)
    print(f"\n{'模型':<15} | {'条件':<18} | {'hit3率':>7} | {'lift':>6} | {'ROI':>8} | {'投注数':>7} | {'净利润':>9}")
    print("  " + "-" * 75)

    filters = [(0, 0, '无过滤'), (1.2, 0, 'conf>=1.2'), (1.5, 0, 'conf>=1.5'),
               (2.0, 0, 'conf>=2.0'), (1.2, 20, 'c>=1.2 s>=20'), (1.2, 25, 'c>=1.2 s>=25')]
    for name, fn in [('BS CPT', bs_predict), ('OE CPT', oe_predict), ('BS+OE', vote_predict)]:
        for ct, st, label in filters:
            s = compute_stats(all_draws, fn, conf_thresh=ct, sample_thresh=st)
            if s['zu6_total'] > 0:
                print(f"{name:<15} | {label:<18} | {s['hr3']:>6.2f}% | {s['lift']:>5.2f}x | "
                      f"{s['roi']:>7.2f}% | {s['zu6_total']:>7d} | {s['profit']:>+8,d}元")

    # 5. OE CPT 的"差一位"诊断
    print("\n" + "=" * 100)
    print("  5. OE CPT 差一位诊断 (对比 BS CPT)")
    print("=" * 100)
    for name, fn in [('BS CPT', bs_predict), ('OE CPT', oe_predict), ('BS+OE', vote_predict)]:
        hit2_missing_rank = Counter()
        hit2_total = 0
        for i in range(100, n):
            r = fn(all_draws, i)
            top6 = r['top6']
            actual = set(all_draws[i])
            if classify_type(all_draws[i]) == 'zu6' and len(actual & top6) == 2:
                hit2_total += 1
                miss = list(actual - top6)[0]
                # 没办法知道排名，因为我们没有ranking信息
                # 但可以用缺失数字 vs 第6位的分数差
        # 跳过这个，用之前的结果

    # 6. 最后汇总
    print("\n" + "=" * 100)
    print("  最终汇总")
    print("=" * 100)
    print(f"\n{'模型':<18} | {'hit3率':>7} | {'lift':>6} | {'vs BS CPT':>9} | {'ROI':>8} | {'净利润':>9}")
    print("  " + "-" * 60)
    base_hr3 = results['BS CPT']['hr3']
    for name, fn in models:
        s = results[name]
        delta = s['hr3'] - base_hr3
        print(f"{name:<18} | {s['hr3']:>6.2f}% | {s['lift']:>5.2f}x | {delta:>+8.2f}% | "
              f"{s['roi']:>7.2f}% | {s['profit']:>+8,d}元")


if __name__ == '__main__':
    main()