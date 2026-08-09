# -*- coding: utf-8 -*-
"""
backtest_precision2.py — 三个方向深入验证

方向1: walk-forward 分段验证 4码正ROI 是否稳定（排除噪音）
方向2: 纯CPT (alpha=0.0) 全套重跑，对比融合模型
方向3: 4码置信度策略 (conf>=2.0 每期都投) + 4码过滤网格

经济模型（诚实口径，严格规则）:
- 组六复式k码: 成本 C(k,3)*2 元
- 只有"组六 且 三码全在预测集内"才中奖 173元
- 组三/豹子期一律视为输（组六复式不覆盖它们）
- 不涉及组三误判
"""
import sys
import math
from pathlib import Path
from collections import Counter, defaultdict

sys.path.insert(0, str(Path(__file__).parent / 'pl3'))
sys.path.insert(0, str(Path(__file__).parent))

import predictor_v10 as v10

REWARD = 173
THEORETICAL = {k: math.comb(k, 3) / math.comb(10, 3) for k in range(3, 11)}


def cost(k):
    return math.comb(k, 3) * 2


def parse_line(line):
    parts = line.strip().split()
    if len(parts) >= 5:
        try:
            return [int(parts[2]), int(parts[3]), int(parts[4])]
        except ValueError:
            return None
    return None


def classify_type(digits):
    c = Counter(digits)
    counts = sorted(c.values(), reverse=True)
    if counts[0] == 3:
        return 'baozi'
    elif counts[0] == 2:
        return 'zu3'
    else:
        return 'zu6'


def build_cumulative_cpt(draws, end_idx, fb_thresh):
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


def blend_fused(cpt_probs, freq_scores, entropy, alpha):
    max_entropy = math.log2(10)
    blend_w = alpha * (entropy / max_entropy)
    blend_w = max(0.05, min(blend_w, 0.6))
    cpt_max = max(cpt_probs.values()) if cpt_probs else 1.0
    freq_max = max(freq_scores.values()) if freq_scores else 1.0
    scale_factor = cpt_max / freq_max if freq_max > 0 else 1.0
    scaled_freq = {d: freq_scores.get(d, 1.0) * scale_factor for d in range(10)}
    fused = {}
    for d in range(10):
        cp = cpt_probs.get(d, 0.1)
        sf = scaled_freq.get(d, 0.1)
        fused[d] = cp * (1 - blend_w) + sf * blend_w
    return fused


def precompute(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        all_draws = [parsed for line in f if (parsed := parse_line(line))]
    n = len(all_draws)
    print(f"有效开奖数: {n}, 回测期数: {n - 100}")
    periods = []
    for i in range(100, n):
        if (i - 100) % 2000 == 0:
            print(f"  预计算进度: {i-100}/{n-100}")
        cpt_data = build_cumulative_cpt(all_draws, i, v10.CURRENT_PARAMS['fallback_threshold'])
        cpt_result = v10._predict_from_cpt(cpt_data, all_draws, i)
        periods.append({
            'cpt_probs': cpt_result['probs'],
            'freq': v10._compute_freq_scores(all_draws, i),
            'entropy': v10._compute_entropy(cpt_result['probs']),
            'sample': cpt_result['sample_count'],
            'actual': tuple(all_draws[i]),
            'ctype': classify_type(all_draws[i]),
        })
    return periods


def evaluate(periods, alpha, k, conf_thresh=0.0, sample_thresh=0):
    n_bets = 0
    n_hit = 0
    zu6_periods = 0
    zu6_hits = 0
    c = cost(k)
    for p in periods:
        fused = blend_fused(p['cpt_probs'], p['freq'], p['entropy'], alpha)
        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
        conf = ranked[0][1]
        topk = set(d for d, _ in ranked[:k])
        if conf < conf_thresh or p['sample'] < sample_thresh:
            continue
        n_bets += 1
        actual_set = set(p['actual'])
        if p['ctype'] == 'zu6':
            zu6_periods += 1
            if actual_set.issubset(topk):
                n_hit += 1
                zu6_hits += 1
    cost_total = n_bets * c
    reward_total = n_hit * REWARD
    profit = reward_total - cost_total
    roi = profit / cost_total * 100 if cost_total else float('nan')
    hit_rate = zu6_hits / zu6_periods * 100 if zu6_periods else float('nan')
    lift = (zu6_hits / zu6_periods) / THEORETICAL[k] if zu6_periods else float('nan')
    return {
        'n_bets': n_bets, 'n_hit': n_hit, 'cost_total': cost_total,
        'reward_total': reward_total, 'profit': profit, 'roi': roi,
        'zu6_periods': zu6_periods, 'zu6_hits': zu6_hits,
        'hit_rate': hit_rate, 'lift': lift,
    }


def main():
    filepath = r'D:\ai\p3yc\pl3开奖历史.txt'
    periods = precompute(filepath)
    n = len(periods)

    # ============================================================
    # 方向1: walk-forward 分段验证 4码正ROI 稳定性
    # ============================================================
    print("\n" + "=" * 100)
    print("  方向1: walk-forward 分段验证最优组合 (4码@alpha0.6@conf>=2.0@sample>=20)")
    print("=" * 100)
    # 把7574期按时间切4段
    segs = [(0, n//4), (n//4, n//2), (n//2, 3*n//4), (3*n//4, n)]
    seg_names = ['第1段(最早)', '第2段', '第3段', '第4段(最近)']
    best = (4, 0.6, 2.0, 20)
    print(f"\n策略: {best[0]}码@alpha{best[1]}@conf>={best[2]}@sample>={best[3]}")
    print(f"\n{'段':<12} | {'投注数':>6} | {'命中':>5} | {'ROI':>8} | {'命中率':>8} | {'lift':>6} | {'净利润':>9}")
    print("  " + "-" * 65)
    for name, (s, e) in zip(seg_names, segs):
        seg_periods = periods[s:e]
        r = evaluate(seg_periods, best[1], best[0], best[2], best[3])
        print(f"{name:<12} | {r['n_bets']:>6d} | {r['n_hit']:>5d} | {r['roi']:>7.2f}% | "
              f"{r['hit_rate']:>7.2f}% | {r['lift']:>5.2f}x | {r['profit']:>+8,}元")

    # 全量对照
    r_all = evaluate(periods, best[1], best[0], best[2], best[3])
    print(f"{'全量':<12} | {r_all['n_bets']:>6d} | {r_all['n_hit']:>5d} | {r_all['roi']:>7.2f}% | "
          f"{r_all['hit_rate']:>7.2f}% | {r_all['lift']:>5.2f}x | {r_all['profit']:>+8,}元")

    # 也验证其他4码组合的稳定性
    print("\n  4码候选策略分段稳定性:")
    cands = [(4, 0.6, 2.0, 20), (4, 0.6, 2.0, 15), (4, 0.6, 2.0, 0), (4, 1.0, 2.0, 20)]
    for (k, a, ct, st) in cands:
        seg_rois = []
        for (s, e) in segs:
            r = evaluate(periods[s:e], a, k, ct, st)
            seg_rois.append(r['roi'])
        r_all = evaluate(periods, a, k, ct, st)
        pos = sum(1 for x in seg_rois if x > 0)
        print(f"  {k}码@alpha{a}@conf>={ct}@sample>={st:<2}: 全量ROI={r_all['roi']:>7.2f}% | "
              f"分段ROI={['%.1f'%x for x in seg_rois]} | 正ROI段数={pos}/4 | 投注数={r_all['n_bets']}")

    # ============================================================
    # 方向2: 纯CPT alpha=0.0 全套重跑
    # ============================================================
    print("\n" + "=" * 100)
    print("  方向2: alpha 全扫描 (含纯CPT alpha=0.0) — 码数固定对比")
    print("=" * 100)
    print(f"\n{'码数':>4} | {'alpha':>5} | {'含义':>10} | {'ROI':>8} | {'命中率':>8} | {'lift':>6} | {'投注数':>7} | {'净利润':>9}")
    print("  " + "-" * 75)
    alpha_names = {0.0: '纯CPT', 0.2: 'CPT为主', 0.4: '默认', 0.6: '偏freq', 0.8: 'freq为主', 1.0: '纯freq'}
    # 无过滤全量
    for k in (4, 5, 6):
        for a in (0.0, 0.4, 1.0):
            r = evaluate(periods, a, k)
            print(f"{k:>4} | {a:>5} | {alpha_names[a]:>10} | {r['roi']:>7.2f}% | "
                  f"{r['hit_rate']:>7.2f}% | {r['lift']:>5.2f}x | {r['n_bets']:>7d} | {r['profit']:>+8,}元")

    # 纯CPT的过滤网格
    print("\n  纯CPT (alpha=0.0) 过滤网格:")
    print(f"{'conf/sample':>12}", end="")
    for st in (0, 15, 20, 25):
        print(f" | {f's>={st}':>20}", end="")
    print()
    print("  " + "-" * 95)
    for ct in (0.0, 1.2, 1.5, 2.0):
        row = f"{'c>='+str(ct):>12}"
        for st in (0, 15, 20, 25):
            r = evaluate(periods, 0.0, 4, ct, st)
            if r['n_bets'] == 0:
                cell = "  --无数据--  "
            else:
                cell = f"{r['roi']:.1f}%({r['hit_rate']:.1f}%/{r['lift']:.2f}x/{r['n_bets']})"
            row += f" | {cell:>20}"
        print(row)

    # ============================================================
    # 方向3: 4码置信度策略 — conf>=2.0 每期都投
    # ============================================================
    print("\n" + "=" * 100)
    print("  方向3: 4码置信度策略深挖")
    print("=" * 100)
    print("\n  A. 不同 alpha 下 4码 conf>=2.0 每期都投 (sample>=0):")
    print(f"\n{'alpha':>6} | {'ROI':>8} | {'命中率':>8} | {'lift':>6} | {'投注数':>7} | {'净利润':>9}")
    print("  " + "-" * 55)
    for a in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        r = evaluate(periods, a, 4, 2.0, 0)
        print(f"{a:>6} | {r['roi']:>7.2f}% | {r['hit_rate']:>7.2f}% | {r['lift']:>5.2f}x | "
              f"{r['n_bets']:>7d} | {r['profit']:>+8,}元")

    print("\n  B. 4码 conf>=2.0 的 liftover 分析（每组过滤）:")
    print(f"\n{'sample阈值':>12} | {'ROI':>8} | {'命中率':>8} | {'lift':>6} | {'投注数':>7} | {'净利润':>9}")
    print("  " + "-" * 55)
    for st in (0, 10, 15, 20, 25, 30):
        for a in (0.6, 0.0):
            r = evaluate(periods, a, 4, 2.0, st)
            print(f"alpha{a} s>={st:<4} | {r['roi']:>7.2f}% | {r['hit_rate']:>7.2f}% | {r['lift']:>5.2f}x | "
                  f"{r['n_bets']:>7d} | {r['profit']:>+8,}元")
        print()

    # 4码最佳组合 top 汇总
    print("\n  4码 全部组合排行 (n_bets>=50):")
    cands = []
    for a in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        for ct in (0.0, 1.0, 1.2, 1.5, 2.0, 2.5):
            for st in (0, 10, 15, 20, 25, 30):
                r = evaluate(periods, a, 4, ct, st)
                if r['n_bets'] >= 50 and r['roi'] == r['roi']:
                    cands.append((r['roi'], a, ct, st, r['n_bets'], r['hit_rate'], r['lift'], r['profit']))
    cands.sort(reverse=True)
    print(f"\n{'#':>3} | {'策略':>30} | {'ROI':>8} | {'命中率':>8} | {'lift':>6} | {'投注数':>7} | {'净利润':>10}")
    print("  " + "-" * 80)
    for i, (roi, a, ct, st, nb, hr, lift, pf) in enumerate(cands[:15]):
        strat = f"4码@alpha{a}@conf>={ct}@sample>={st}"
        print(f"{i+1:>3} | {strat:>30} | {roi:>7.2f}% | {hr:>7.2f}% | {lift:>5.2f}x | {nb:>7d} | {pf:>+9,}元")

    print("\n" + "=" * 100)
    print("  综合结论")
    print("=" * 100)
    # 汇总 alpha 对 lift 的影响（无过滤）
    print("\n  lift 随 alpha 变化 (无过滤):")
    for a in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        r5 = evaluate(periods, a, 5)
        r6 = evaluate(periods, a, 6)
        print(f"    alpha={a}: 5码lift={r5['lift']:.3f}x, 6码lift={r6['lift']:.3f}x")


if __name__ == '__main__':
    main()