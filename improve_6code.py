# -*- coding: utf-8 -*-
"""
improve_6code.py — 提升6码命中率的改进方案回测

诊断背景：5394组六期中，hit3=18.00%，hit2=51.37%
51%的组六期只差1位数字，且缺失数字均匀分布在7-10位。
说明评分系统区分度不够，需要改进排序精度。

方案1: 纯CPT vs 融合 vs 纯频率
方案2: 二次排序（当#6-#7差距<阈值时用v7频率做tiebreaker）
方案3: 纯CPT + 二次排序
方案4: 不同fallback阈值
"""
import sys
import math
from pathlib import Path
from collections import Counter, defaultdict

sys.path.insert(0, str(Path(__file__).parent / 'pl3'))
sys.path.insert(0, str(Path(__file__).parent))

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
    else: return 'zu6'


def build_cpt(draws, end_idx, fb):
    cpt2 = defaultdict(lambda: Counter())
    tot2 = Counter()
    cpt1 = defaultdict(lambda: Counter())
    tot1 = Counter()
    for j in range(end_idx - 1):
        prev = v10._bs_pat(draws[j-1]) if j > 0 else v10._bs_pat(draws[0])
        curr = v10._bs_pat(draws[j])
        key = (prev, curr)
        for d in draws[j+1]:
            cpt2[key][d] += 1
        tot2[key] += 3
        for d in draws[j+1]:
            cpt1[curr][d] += 1
        tot1[curr] += 3
    return (cpt2, tot2, cpt1, tot1)


def main():
    filepath = r'D:\ai\p3yc\pl3开奖历史.txt'
    with open(filepath, 'r', encoding='utf-8') as f:
        all_draws = [parsed for line in f if (parsed := parse_line(line))]
    n = len(all_draws)

    # 预计算每期的CPT/pure排名/fused排名/频率
    print("预计算中...")
    periods = []
    for i in range(100, n):
        if (i - 100) % 2000 == 0:
            print(f"  {i-100}/{n-100}")
        cpt_data = build_cpt(all_draws, i, 10)
        cpt_r = v10._predict_from_cpt(cpt_data, all_draws, i)
        freq = v10._compute_freq_scores(all_draws, i)
        entropy = v10._compute_entropy(cpt_r['probs'])

        # 融合排名
        max_entropy = math.log2(10)
        blend_w = 0.4 * (entropy / max_entropy)
        blend_w = max(0.05, min(blend_w, 0.6))
        cpt_max = max(cpt_r['probs'].values()) or 1.0
        freq_max = max(freq.values()) or 1.0
        scale = cpt_max / freq_max if freq_max > 0 else 1.0
        fused = {}
        for d in range(10):
            fused[d] = cpt_r['probs'].get(d, 0.1) * (1 - blend_w) + freq.get(d, 0.1) * scale * blend_w
        fused_ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)

        periods.append({
            'actual': all_draws[i],
            'ctype': classify_type(all_draws[i]),
            'fused_ranked': fused_ranked,
            'pure_ranked': cpt_r['ranked'],
            'freq': freq,
            'sample': cpt_r['sample_count'],
        })

    print(f"完成: {len(periods)}期\n")

    def compute_stats(ranked_fn, k=6, conf_thresh=0, sample_thresh=0):
        """ranked_fn(p) 返回排名列表 [(d,score),...]"""
        zu6_hits = Counter()
        zu6_total = 0
        n_bets = 0
        for p in periods:
            ranked = ranked_fn(p)
            if ranked[0][1] < conf_thresh or p['sample'] < sample_thresh:
                continue
            n_bets += 1
            topk = set(d for d, _ in ranked[:k])
            actual_set = set(p['actual'])
            matched = len(actual_set & topk)
            if p['ctype'] == 'zu6':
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
        return {
            'hit3': zu6_hits[3], 'hit2': zu6_hits[2], 'hit1': zu6_hits[1], 'hit0': zu6_hits[0],
            'zu6_total': zu6_total, 'hr3': hr3, 'hr2': hr2, 'lift': lift, 'roi': roi,
            'profit': profit, 'n_bets': n_bets,
        }

    # ============================
    # 方案1: 纯CPT vs 融合 vs 纯频率
    # ============================
    print("=" * 100)
    print("  方案1: 纯CPT vs 融合(alpha=0.4) vs 纯频率 (无过滤)")
    print("=" * 100)
    print(f"\n{'排名方案':<20} | {'hit3率':>7} | {'hit2率':>7} | {'hit2+hit3':>9} | "
          f"{'lift':>6} | {'ROI':>8} | {'净利润':>8}")
    print("  " + "-" * 70)

    for key, name in [('fused_ranked', '融合(alpha=0.4)'), ('pure_ranked', '纯CPT')]:
        s = compute_stats(lambda p: p[key])
        print(f"{name:<20} | {s['hr3']:>6.2f}% | {s['hr2']:>6.2f}% | "
              f"{(s['hit3']+s['hit2'])/s['zu6_total']*100:>7.2f}% | {s['lift']:>5.2f}x | "
              f"{s['roi']:>7.2f}% | {s['profit']:>+7,d}元")
    # 纯频率
    s = compute_stats(lambda p: sorted(p['freq'].items(), key=lambda x: x[1], reverse=True))
    print(f"{'纯频率(alpha=1.0)':<20} | {s['hr3']:>6.2f}% | {s['hr2']:>6.2f}% | "
          f"{(s['hit3']+s['hit2'])/s['zu6_total']*100:>7.2f}% | {s['lift']:>5.2f}x | "
          f"{s['roi']:>7.2f}% | {s['profit']:>+7,d}元")

    # ============================
    # 方案2: 二次排序 (融合排名, 当#6-#7差距<阈值时用v7频率tiebreaker)
    # ============================
    print("\n" + "=" * 100)
    print("  方案2: 二次排序 (融合排名, 当#6-#7差距<阈值时用v7频率决定)")
    print("=" * 100)
    print(f"\n{'方案':<20} | {'hit3率':>7} | {'hit2率':>7} | {'hit2+hit3':>9} | "
          f"{'lift':>6} | {'ROI':>8} | {'swap次数':>8}")
    print("  " + "-" * 70)

    for gap_thresh in [0.05, 0.1, 0.15, 0.2, 0.3]:
        swap_cnt = 0

        def rerank_fn(p, gt=gap_thresh):
            nonlocal swap_cnt
            ranked = p['fused_ranked']
            score6 = ranked[5][1]
            score7 = ranked[6][1]
            top6 = [d for d, _ in ranked[:6]]
            if score6 - score7 < gt:
                freq6 = p['freq'].get(top6[5], 0)
                freq7 = p['freq'].get(ranked[6][0], 0)
                if freq7 > freq6:
                    top6[5] = ranked[6][0]
                    swap_cnt += 1
            return [(d, 1.0) for d in top6]  # 只传排名不传分数

        # 手动统计（因为compute_stats需要排序函数）
        zu6_hits = Counter()
        zu6_total = 0
        swap_cnt = 0
        for p in periods:
            ranked = p['fused_ranked']
            score6 = ranked[5][1]
            score7 = ranked[6][1]
            top6 = [d for d, _ in ranked[:6]]
            if score6 - score7 < gap_thresh:
                freq6 = p['freq'].get(top6[5], 0)
                freq7 = p['freq'].get(ranked[6][0], 0)
                if freq7 > freq6:
                    top6[5] = ranked[6][0]
                    swap_cnt += 1
            top6_set = set(top6)
            actual_set = set(p['actual'])
            matched = len(actual_set & top6_set)
            if p['ctype'] == 'zu6':
                zu6_total += 1
                zu6_hits[matched] += 1
        cost = math.comb(6, 3) * 2
        profit = zu6_hits[3] * 173 - zu6_total * cost
        roi = profit / (zu6_total * cost) * 100 if zu6_total else float('nan')
        hr3 = zu6_hits[3] / zu6_total * 100 if zu6_total else float('nan')
        hr2 = zu6_hits[2] / zu6_total * 100 if zu6_total else float('nan')
        theor = math.comb(6, 3) / math.comb(10, 3)
        lift = (zu6_hits[3] / zu6_total) / theor if zu6_total else float('nan')
        print(f"gap<{gap_thresh:<4} (融合)       | {hr3:>6.2f}% | {hr2:>6.2f}% | "
              f"{(zu6_hits[3]+zu6_hits[2])/zu6_total*100:>7.2f}% | {lift:>5.2f}x | "
              f"{roi:>7.2f}% | {swap_cnt:>8d}")

    # ============================
    # 方案3: 纯CPT + 二次排序
    # ============================
    print("\n" + "=" * 100)
    print("  方案3: 纯CPT + 二次排序")
    print("=" * 100)
    print(f"\n{'方案':<20} | {'hit3率':>7} | {'hit2率':>7} | {'hit2+hit3':>9} | "
          f"{'lift':>6} | {'ROI':>8}")
    print("  " + "-" * 60)

    for gap_thresh in [0.1, 0.15, 0.2]:
        zu6_hits = Counter()
        zu6_total = 0
        for p in periods:
            ranked = p['pure_ranked']
            score6 = ranked[5][1]
            score7 = ranked[6][1]
            top6 = [d for d, _ in ranked[:6]]
            if score6 - score7 < gap_thresh:
                freq6 = p['freq'].get(top6[5], 0)
                freq7 = p['freq'].get(ranked[6][0], 0)
                if freq7 > freq6:
                    top6[5] = ranked[6][0]
            top6_set = set(top6)
            actual_set = set(p['actual'])
            matched = len(actual_set & top6_set)
            if p['ctype'] == 'zu6':
                zu6_total += 1
                zu6_hits[matched] += 1
        cost = math.comb(6, 3) * 2
        profit = zu6_hits[3] * 173 - zu6_total * cost
        roi = profit / (zu6_total * cost) * 100 if zu6_total else float('nan')
        hr3 = zu6_hits[3] / zu6_total * 100 if zu6_total else float('nan')
        hr2 = zu6_hits[2] / zu6_total * 100 if zu6_total else float('nan')
        theor = math.comb(6, 3) / math.comb(10, 3)
        lift = (zu6_hits[3] / zu6_total) / theor if zu6_total else float('nan')
        print(f"纯CPT gap<{gap_thresh:<4}       | {hr3:>6.2f}% | {hr2:>6.2f}% | "
              f"{(zu6_hits[3]+zu6_hits[2])/zu6_total*100:>7.2f}% | {lift:>5.2f}x | "
              f"{roi:>7.2f}%")

    # ============================
    # 方案4: 不同fallback阈值 (纯CPT)
    # ============================
    print("\n" + "=" * 100)
    print("  方案4: 不同fallback阈值 (纯CPT, 重新构建CPT)")
    print("=" * 100)
    print(f"\n{'fallback':>10} | {'hit3率':>7} | {'hit2率':>7} | {'hit2+hit3':>9} | "
          f"{'lift':>6} | {'ROI':>8}")
    print("  " + "-" * 55)

    for fb in [5, 10, 20, 30, 50]:
        zu6_hits = Counter()
        zu6_total = 0
        for i, p in enumerate(periods):
            if i % 3000 == 0:
                print(f"  fb={fb} progress: {i}/{len(periods)}")
            idx = p['idx'] if 'idx' in p else (100 + i)
            cpt = build_cpt(all_draws, 100 + i, fb)
            r = v10._predict_from_cpt(cpt, all_draws, 100 + i)
            ranked = r['ranked']
            top6 = set(d for d, _ in ranked[:6])
            actual_set = set(p['actual'])
            matched = len(actual_set & top6)
            if p['ctype'] == 'zu6':
                zu6_total += 1
                zu6_hits[matched] += 1
        cost = math.comb(6, 3) * 2
        profit = zu6_hits[3] * 173 - zu6_total * cost
        roi = profit / (zu6_total * cost) * 100 if zu6_total else float('nan')
        hr3 = zu6_hits[3] / zu6_total * 100 if zu6_total else float('nan')
        hr2 = zu6_hits[2] / zu6_total * 100 if zu6_total else float('nan')
        theor = math.comb(6, 3) / math.comb(10, 3)
        lift = (zu6_hits[3] / zu6_total) / theor if zu6_total else float('nan')
        print(f"fb={fb:>4}                | {hr3:>6.2f}% | {hr2:>6.2f}% | "
              f"{(zu6_hits[3]+zu6_hits[2])/zu6_total*100:>7.2f}% | {lift:>5.2f}x | "
              f"{roi:>7.2f}%")

    # ============================
    # 汇总对比
    # ============================
    print("\n" + "=" * 100)
    print("  汇总: 所有方案与基线对比")
    print("=" * 100)
    print(f"\n{'方案':<30} | {'hit3率':>7} | {'lift':>6} | {'提升 vs 基线':>12}")
    print("  " + "-" * 60)

    # 基线
    base = compute_stats(lambda p: p['fused_ranked'])
    base_hr3 = base['hr3']
    print(f"{'基线 v10(alpha=0.4)':<30} | {base_hr3:>6.2f}% | {base['lift']:>5.2f}x | {'---':>12}")

    # 方案1: 纯CPT
    s1 = compute_stats(lambda p: p['pure_ranked'])
    print(f"{'纯CPT(alpha=0.0)':<30} | {s1['hr3']:>6.2f}% | {s1['lift']:>5.2f}x | "
          f"{s1['hr3']-base_hr3:>+11.2f}%")

    # 方案2: 二次排序 gap<0.15
    zu6_hits = Counter()
    zu6_total = 0
    for p in periods:
        ranked = p['fused_ranked']
        score6 = ranked[5][1]
        score7 = ranked[6][1]
        top6 = [d for d, _ in ranked[:6]]
        if score6 - score7 < 0.15:
            freq6 = p['freq'].get(top6[5], 0)
            freq7 = p['freq'].get(ranked[6][0], 0)
            if freq7 > freq6:
                top6[5] = ranked[6][0]
        top6_set = set(top6)
        actual_set = set(p['actual'])
        matched = len(actual_set & top6_set)
        if p['ctype'] == 'zu6':
            zu6_total += 1
            zu6_hits[matched] += 1
    hr3 = zu6_hits[3] / zu6_total * 100 if zu6_total else 0
    lift = (zu6_hits[3] / zu6_total) / (math.comb(6, 3) / math.comb(10, 3)) if zu6_total else 0
    print(f"{'二次排序 gap<0.15':<30} | {hr3:>6.2f}% | {lift:>5.2f}x | "
          f"{hr3-base_hr3:>+11.2f}%")

    # 方案3: 纯CPT + 二次排序
    zu6_hits = Counter()
    zu6_total = 0
    for p in periods:
        ranked = p['pure_ranked']
        score6 = ranked[5][1]
        score7 = ranked[6][1]
        top6 = [d for d, _ in ranked[:6]]
        if score6 - score7 < 0.15:
            freq6 = p['freq'].get(top6[5], 0)
            freq7 = p['freq'].get(ranked[6][0], 0)
            if freq7 > freq6:
                top6[5] = ranked[6][0]
        top6_set = set(top6)
        actual_set = set(p['actual'])
        matched = len(actual_set & top6_set)
        if p['ctype'] == 'zu6':
            zu6_total += 1
            zu6_hits[matched] += 1
    hr3 = zu6_hits[3] / zu6_total * 100 if zu6_total else 0
    lift = (zu6_hits[3] / zu6_total) / (math.comb(6, 3) / math.comb(10, 3)) if zu6_total else 0
    print(f"{'纯CPT+二次排序 gap<0.15':<30} | {hr3:>6.2f}% | {lift:>5.2f}x | "
          f"{hr3-base_hr3:>+11.2f}%")

    # 方案4: fallback=30
    # 使用预计算的数据
    zu6_hits = Counter()
    zu6_total = 0
    for i, p in enumerate(periods):
        if i % 3000 == 0:
            print(f"  fallback=30 progress: {i}/{len(periods)}")
        cpt = build_cpt(all_draws, 100 + i, 30)
        r = v10._predict_from_cpt(cpt, all_draws, 100 + i)
        ranked = r['ranked']
        top6 = set(d for d, _ in ranked[:6])
        actual_set = set(p['actual'])
        matched = len(actual_set & top6)
        if p['ctype'] == 'zu6':
            zu6_total += 1
            zu6_hits[matched] += 1
    hr3 = zu6_hits[3] / zu6_total * 100 if zu6_total else 0
    lift = (zu6_hits[3] / zu6_total) / (math.comb(6, 3) / math.comb(10, 3)) if zu6_total else 0
    print(f"{'fallback=30 (纯CPT)':<30} | {hr3:>6.2f}% | {lift:>5.2f}x | "
          f"{hr3-base_hr3:>+11.2f}%")

    print("\n结论:")
    print("  如果任何方案能在基线基础上明显提升hit3率且lift>1.05，则说明改进有效。")
    print("  如果所有方案均无显著提升，则说明'差一位'是模型区分度的固有瓶颈，")
    print("  不是参数调整能解决的。")


if __name__ == '__main__':
    main()