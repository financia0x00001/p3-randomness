# -*- coding: utf-8 -*-
"""
backtest_precision.py — 命中集精度 × 置信度过滤 × 排名权重 综合经济性回测

经济模型（诚实口径）:
- 每期只要满足过滤条件就投组六复式k码（成本 C(k,3)*2 元）
- 只有"组六且三码全在预测集内"才中奖（173元）
- 组三/豹子期视为输（成本照付）
- 因此 ROI 是"每期都按规则投注"的真实期望，不乐观

维度1（精度）: 码数 k ∈ {4,5,6,7}，看"提升倍率 lift"是否随 k 变化
维度2（过滤）: 置信度阈值 × CPT样本数阈值 网格，看能否靠"少投但准"改善ROI
维度3（排名）: 融合权重 alpha 扫描，看排序精度是否影响 top-k 命中
"""
import sys
import math
from pathlib import Path
from collections import Counter, defaultdict

sys.path.insert(0, str(Path(__file__).parent / 'pl3'))
sys.path.insert(0, str(Path(__file__).parent))

import predictor_v10 as v10

# 组六复式成本: C(k,3) * 2元
def cost(k):
    import math as _m
    return _m.comb(k, 3) * 2

REWARD = 173
THEORETICAL = {k: math.comb(k, 3) / math.comb(10, 3) for k in range(3, 11)}
BREAKEVEN = {k: cost(k) / REWARD for k in range(3, 11)}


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
    """从draws[0:end_idx]累积构建双期BS CPT + 单期fallback CPT"""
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
    """复制v10的自适应融合，但显式传入alpha"""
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
    """单次扫描所有历史期，存下每期的CPT概率、频率、熵、样本数、实际开奖"""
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
        cpt_probs = cpt_result['probs']
        freq = v10._compute_freq_scores(all_draws, i)
        entropy = v10._compute_entropy(cpt_probs)
        periods.append({
            'cpt_probs': cpt_probs,
            'freq': freq,
            'entropy': entropy,
            'sample': cpt_result['sample_count'],
            'actual': tuple(all_draws[i]),
            'ctype': classify_type(all_draws[i]),
        })
    return periods


def evaluate(periods, alpha, k, conf_thresh=0.0, sample_thresh=0):
    """对给定(alpha, k, 过滤条件)统计经济性

    返回: n_bets, n_hit, cost_total, reward_total, profit, roi,
          zu6_periods, zu6_hits, hit_rate_zu6, lift
    """
    n_bets = 0
    n_hit = 0
    zu6_periods = 0
    zu6_hits = 0
    c = cost(k)
    conf_used = []

    for p in periods:
        fused = blend_fused(p['cpt_probs'], p['freq'], p['entropy'], alpha)
        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
        conf = ranked[0][1]
        topk = set(d for d, _ in ranked[:k])

        if conf < conf_thresh or p['sample'] < sample_thresh:
            continue

        n_bets += 1
        conf_used.append(conf)
        actual_set = set(p['actual'])
        if p['ctype'] == 'zu6':
            zu6_periods += 1
            if actual_set.issubset(topk):
                n_hit += 1
                zu6_hits += 1
        else:
            # 组三/豹子：如果三码也全在集合内（豹子/组三的号码集合），不算组六中奖
            pass

    cost_total = n_bets * c
    reward_total = n_hit * REWARD
    profit = reward_total - cost_total
    roi = profit / cost_total * 100 if cost_total else float('nan')
    hit_rate_zu6 = zu6_hits / zu6_periods * 100 if zu6_periods else float('nan')
    lift = hit_rate_zu6 / 100 / THEORETICAL[k] if zu6_periods else float('nan')

    return {
        'n_bets': n_bets, 'n_hit': n_hit,
        'cost_total': cost_total, 'reward_total': reward_total,
        'profit': profit, 'roi': roi,
        'zu6_periods': zu6_periods, 'zu6_hits': zu6_hits,
        'hit_rate_zu6': hit_rate_zu6, 'lift': lift,
    }


def main():
    filepath = r'D:\ai\p3yc\pl3开奖历史.txt'
    periods = precompute(filepath)
    n_periods = len(periods)

    print("\n" + "=" * 100)
    print("  维度1: 码数精度扫描 (alpha=0.4, 无过滤, 诚实口径·每期都投)")
    print("=" * 100)
    print(f"\n{'码数':>4} | {'成本/期':>6} | {'盈亏平衡':>8} | {'理论随机':>8} | "
          f"{'组六命中':>8} | {'提升倍率':>8} | {'总投注':>10} | {'总奖金':>10} | "
          f"{'净利润':>10} | {'ROI':>8}")
    print("  " + "-" * 100)

    for k in (4, 5, 6, 7):
        r = evaluate(periods, 0.4, k)
        print(f"{k:>4} | {cost(k):>5}元 | {BREAKEVEN[k]*100:>7.2f}% | {THEORETICAL[k]*100:>7.2f}% | "
              f"{r['hit_rate_zu6']:>7.2f}% | {r['lift']:>7.3f}x | {r['cost_total']:>9,}元 | {r['reward_total']:>9,}元 | "
              f"{r['profit']:>+9,}元 | {r['roi']:>7.2f}%")

    # 维度2: 过滤网格
    print("\n" + "=" * 100)
    print("  维度2: 置信度×样本数 过滤网格 (alpha=0.4)")
    print("=" * 100)
    print("  [每格格式: ROI%(命中率% / 提升倍率 / 投注期数)]")
    print("=" * 100)

    conf_thresholds = [0.0, 0.8, 1.0, 1.2, 1.5, 2.0]
    sample_thresholds = [0, 15, 20, 25]

    for k in (5, 6):
        print(f"\n--- 码数 k={k} (成本{cost(k)}元/期) ---")
        header = f"{'conf/sample':>10}" + "".join(f" | {f's>={s}':>22}" for s in sample_thresholds)
        print(header)
        print("  " + "-" * (len(header) + 2))
        for ct in conf_thresholds:
            row = f"{'c>='+str(ct):>10}"
            for st in sample_thresholds:
                r = evaluate(periods, 0.4, k, ct, st)
                if r['n_bets'] == 0:
                    cell = "  -- 无数据  --  "
                else:
                    cell = f"{r['roi']:>5.1f}%({r['hit_rate_zu6']:.1f}%/{r['lift']:.2f}x/{r['n_bets']})"
                row += f" | {cell:>22}"
            print(row)

    # 维度3: alpha扫描
    print("\n" + "=" * 100)
    print("  维度3: 融合权重 alpha 扫描 (无过滤, 码数固定)")
    print("=" * 100)
    print(f"\n{'alpha':>6} | {'含义':>22} |", end="")
    for k in (5, 6):
        print(f"{f'{k}码ROI':>10} | {f'{k}码命中':>10} | {f'{k}码lift':>10} |", end="")
    print()
    print("  " + "-" * 100)

    alphas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    alpha_names = {0.0: '纯CPT', 0.2: 'CPT为主', 0.4: '当前默认', 0.6: '融合偏freq', 0.8: '频率为主', 1.0: '纯v7频率'}
    for a in alphas:
        line = f"{a:>6} | {alpha_names[a]:>22} |"
        for k in (5, 6):
            r = evaluate(periods, a, k)
            line += f"{r['roi']:>9.2f}% | {r['hit_rate_zu6']:>9.2f}% | {r['lift']:>9.3f}x |"
        print(line)

    # 最佳组合汇总
    print("\n" + "=" * 100)
    print("  最佳组合 Top 排行 (按ROI, 需n_bets>=100)")
    print("=" * 100)
    candidates = []
    for k in (4, 5, 6, 7):
        for a in alphas:
            for ct in conf_thresholds:
                for st in sample_thresholds:
                    r = evaluate(periods, a, k, ct, st)
                    if r['n_bets'] >= 100 and r['roi'] == r['roi']:  # not nan
                        candidates.append((r['roi'], k, a, ct, st, r['n_bets'], r['hit_rate_zu6'], r['lift'], r['profit']))
    candidates.sort(reverse=True)
    print(f"\n{'#':>3} | {'策略':>28} | {'ROI':>8} | {'命中率':>8} | {'lift':>6} | {'投注数':>7} | {'净利润':>10}")
    print("  " + "-" * 85)
    for i, (roi, k, a, ct, st, nb, hr, lift, pf) in enumerate(candidates[:15]):
        strat = f"{k}码@alpha{a}@conf>={ct}@sample>={st}"
        print(f"{i+1:>3} | {strat:>28} | {roi:>7.2f}% | {hr:>7.2f}% | {lift:>5.2f}x | {nb:>7d} | {pf:>+9,}元")

    print("\n" + "=" * 100)
    print("  结论")
    print("=" * 100)
    # 关键结论：lift随k怎么变
    print("\n  提升倍率随码数变化 (alpha=0.4, 无过滤):")
    for k in (4, 5, 6, 7):
        r = evaluate(periods, 0.4, k)
        print(f"    {k}码: 命中率 {r['hit_rate_zu6']:.2f}% / 理论 {THEORETICAL[k]*100:.2f}% = lift {r['lift']:.3f}x")


if __name__ == '__main__':
    main()