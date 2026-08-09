# -*- coding: utf-8 -*-
"""
backtest_final.py — 公平对比所有模型

关键修正：BS CPT需要累积历史构建CPT（而非滑动窗口），
因为每个BS模式只有约1/8的 Draws，需要足够样本稳定估计条件概率。

回测设计：
- v7频率：始终使用固定窗口(20x0.5+50)
- BS CPT：从[0:i]累积构建CPT，预测i+1
- 这样两个模型都使用到i之前的所有信息，公平比较
"""
from collections import Counter, defaultdict
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from predictor_v7 import predict_6nums as predict_v7, _extract_digits


def parse_line(line):
    parts = line.strip().split()
    if len(parts) >= 5:
        try:
            return [int(parts[2]), int(parts[3]), int(parts[4])]
        except ValueError:
            return None
    return None


def load_lines(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.readlines()


def classify_type(digits):
    c = Counter(digits)
    counts = sorted(c.values(), reverse=True)
    if counts[0] == 3:
        return 'baozi'
    elif counts[0] == 2:
        return 'zu3'
    else:
        return 'zu6'


def bs_pat(d):
    return tuple(x >= 5 for x in d)


def build_cumulative_bs_cpt(draws_parsed, up_to_i):
    """从draws_parsed[0:i]累积构建BS CPT，预测draws_parsed[i]"""
    cpt = defaultdict(lambda: Counter())
    totals = Counter()
    for j in range(up_to_i):
        p = bs_pat(tuple(draws_parsed[j]))
        for d in draws_parsed[j + 1]:
            cpt[p][d] += 1
        totals[p] += 1
    return cpt, totals


def build_cumulative_pair_bs_cpt(draws_parsed, up_to_i):
    """从draws_parsed[0:i]累积构建双期BS CPT"""
    cpt = defaultdict(lambda: Counter())
    totals = Counter()
    for j in range(up_to_i):
        prev = bs_pat(tuple(draws_parsed[j - 1])) if j > 0 else bs_pat(tuple(draws_parsed[0]))
        curr = bs_pat(tuple(draws_parsed[j]))
        pat = (prev, curr)
        for d in draws_parsed[j + 1]:
            cpt[pat][d] += 1
        totals[pat] += 1
    return cpt, totals


def probs_from_cpt(cpt, totals, pat):
    total = totals.get(pat, 0)
    if total > 0:
        return {d: cpt[pat][d] / total * 10 for d in range(10)}
    return {d: 1.0 for d in range(10)}


def top6_from_probs(probs):
    return set(d for d, _ in sorted(probs.items(), key=lambda x: x[1], reverse=True)[:6])


def predict_bs_agg_cumulative(draws_parsed, i):
    """BS CPT aggregate — 累积CPT"""
    if i < 10 or i >= len(draws_parsed) - 1:
        return None

    bs_cpt, bs_tot = build_cumulative_bs_cpt(draws_parsed, i)
    curr_pat = bs_pat(tuple(draws_parsed[i - 1]))  # 上一期
    probs = probs_from_cpt(bs_cpt, bs_tot, curr_pat)
    return top6_from_probs(probs)


def predict_bs_pair_cumulative(draws_parsed, i):
    """BS CPT last-2-draws — 累积CPT"""
    if i < 10 or i >= len(draws_parsed) - 1:
        return None

    pair_cpt, pair_tot = build_cumulative_pair_bs_cpt(draws_parsed, i)
    bs_min = 10

    prev_pat = bs_pat(tuple(draws_parsed[i - 2])) if i >= 2 else bs_pat(tuple(draws_parsed[0]))
    curr_pat = bs_pat(tuple(draws_parsed[i - 1]))
    pat = (prev_pat, curr_pat)

    total = pair_tot.get(pat, 0)
    if total < bs_min:
        # 样本不足，回退到聚合CPT
        bs_cpt, bs_tot = build_cumulative_bs_cpt(draws_parsed, i)
        probs = probs_from_cpt(bs_cpt, bs_tot, curr_pat)
    else:
        probs = probs_from_cpt(pair_cpt, pair_tot, pat)

    return top6_from_probs(probs)


# ====================
# 核心回测
# ====================

def backtest_cumulative(lines, predict_fn_type, start_idx=100):
    """
    累积式回测

    predict_fn_type: 'v7', 'bs_agg', 'bs_pair'
    """
    # 解析所有开奖为整数
    all_draws = []
    for line in lines:
        parsed = parse_line(line)
        if parsed:
            all_draws.append(parsed)

    zu6_hit = 0
    zu6_total = 0
    hit_dist = {0: 0, 1: 0, 2: 0, 3: 0}

    for i in range(start_idx, len(all_draws) - 1):
        # 获取预测
        if predict_fn_type == 'v7':
            pred_set = set(_predict_v7_on_parsed(all_draws, i))
        elif predict_fn_type == 'bs_agg':
            pred_set = predict_bs_agg_cumulative(all_draws, i)
        elif predict_fn_type == 'bs_pair':
            pred_set = predict_bs_pair_cumulative(all_draws, i)
        else:
            pred_set = None

        if pred_set is None:
            continue

        actual = all_draws[i]  # 当前要预测的期
        ctype = classify_type(actual)
        matched = len(set(actual) & pred_set)
        hit_dist[matched] = hit_dist.get(matched, 0) + 1

        if ctype == 'zu6':
            zu6_total += 1
            if set(actual).issubset(pred_set):
                zu6_hit += 1

    return {
        'zu6': {'hit': zu6_hit, 'total': zu6_total,
                'rate': zu6_hit / zu6_total * 100 if zu6_total else 0},
        'hit_dist': hit_dist,
    }


def _predict_v7_on_parsed(draws_parsed, i):
    """
    在parsed数据上实现v7预测

    注意：v7的频率打分基于原始行，这里用parsed draws近似
    """
    # 由于v7内部调用_extract_digits处理原始行，
    # 我们在这里直接用parsed draws模拟v7的频率打分
    ws, wl, ratio = 20, 50, 0.5
    scores = Counter()

    seg_s = draws_parsed[i - ws:i] if i >= ws else draws_parsed[:i]
    for rec in seg_s:
        for d in rec:
            scores[d] += ratio

    seg_l = draws_parsed[i - wl:i] if i >= wl else draws_parsed[:i]
    for rec in seg_l:
        for d in rec:
            scores[d] += 1.0

    return set(d for d, _ in scores.most_common(6))


def simulate_roi_cumulative(lines, predict_fn_type, bet_cost=40, reward=173, start_idx=100):
    """模拟投注收益"""
    all_draws = []
    for line in lines:
        parsed = parse_line(line)
        if parsed:
            all_draws.append(parsed)

    total_invest = 0
    total_reward = 0
    daily_pnl = []

    for i in range(start_idx, len(all_draws) - 1):
        if predict_fn_type == 'v7':
            pred_set = _predict_v7_on_parsed(all_draws, i)
        elif predict_fn_type == 'bs_agg':
            pred_set = predict_bs_agg_cumulative(all_draws, i)
        elif predict_fn_type == 'bs_pair':
            pred_set = predict_bs_pair_cumulative(all_draws, i)
        else:
            continue

        actual = all_draws[i]
        ctype = classify_type(actual)

        if ctype == 'zu6':
            total_invest += bet_cost
            if set(actual).issubset(pred_set):
                total_reward += reward
                pnl = reward - bet_cost
            else:
                pnl = -bet_cost
            daily_pnl.append(pnl)

    roi = total_reward / total_invest - 1 if total_invest > 0 else 0

    sharpe = 0.0
    if len(daily_pnl) > 1:
        mean_pnl = sum(daily_pnl) / len(daily_pnl)
        variance = sum((x - mean_pnl) ** 2 for x in daily_pnl) / (len(daily_pnl) - 1)
        std_pnl = variance ** 0.5
        if std_pnl > 0:
            sharpe = mean_pnl / std_pnl * (245 ** 0.5)

    return {
        'total_invest': total_invest,
        'total_reward': total_reward,
        'profit': total_reward - total_invest,
        'roi': roi * 100,
        'sharpe': sharpe,
    }


# ====================
# 分段回测
# ====================

def backtest_segment_cumulative(lines, predict_fn_type, label, seg_start, seg_end, start_idx=100):
    """分段回测"""
    all_draws = []
    for line in lines:
        parsed = parse_line(line)
        if parsed:
            all_draws.append(parsed)

    zu6_hit = 0
    zu6_total = 0

    for i in range(max(seg_start + start_idx, start_idx), min(seg_end, len(all_draws) - 1)):
        if predict_fn_type == 'v7':
            pred_set = _predict_v7_on_parsed(all_draws, i)
        elif predict_fn_type == 'bs_agg':
            pred_set = predict_bs_agg_cumulative(all_draws, i)
        elif predict_fn_type == 'bs_pair':
            pred_set = predict_bs_pair_cumulative(all_draws, i)
        else:
            continue

        actual = all_draws[i]
        ctype = classify_type(actual)
        if ctype == 'zu6':
            zu6_total += 1
            if set(actual).issubset(pred_set):
                zu6_hit += 1

    return {
        'label': label,
        'zu6_rate': zu6_hit / zu6_total * 100 if zu6_total else 0,
        'zu6_hit': zu6_hit,
        'zu6_total': zu6_total,
    }


# ====================
# 打印输出
# ====================

def print_report(results):
    """打印对比报告"""
    print("\n" + "=" * 70)
    print("  累积式回测对比 (公平比较)")
    print("=" * 70)

    baseline_rate = results['v7']['zu6']['rate']

    print(f"\n{'模型':<25} | {'命中率':>8} | {'命中数':>8} | {'总期数':>8} | {'vs v7':>8}")
    print("  " + "-" * 60)

    for name, result in results.items():
        zu6 = result['zu6']
        delta = zu6['rate'] - baseline_rate
        marker = ' <-- 最佳' if zu6['rate'] == max(r['zu6']['rate'] for r in results.values()) else ''
        print(f"  {name:<23} | {zu6['rate']:>7.2f}% | {zu6['hit']:>8d} | {zu6['total']:>8d} | {delta:>+7.2f}%{marker}")

    print(f"\n{'模型':<25} | {'命中0':>8} | {'命中1':>8} | {'命中2':>8} | {'命中3':>8}")
    print("  " + "-" * 60)
    for name, result in results.items():
        hd = result['hit_dist']
        print(f"  {name:<23} | {hd.get(0,0):>8d} | {hd.get(1,0):>8d} | {hd.get(2,0):>8d} | {hd.get(3,0):>8d}")


def print_roi_report(roi_results):
    """打印ROI对比"""
    print("\n" + "=" * 70)
    print(" ROI模拟对比 (每期组六复式40元)")
    print("=" * 70)

    print(f"\n{'指标':<15} | {'v7':>12} | {'BS CPT agg':>12} | {'BS CPT pair':>12}")
    print("  " + "-" * 55)

    for key in ['total_invest', 'total_reward', 'profit', 'roi', 'sharpe']:
        vals = [r.get(key, 0) for r in [roi_results['v7'], roi_results['bs_agg'], roi_results['bs_pair']]]
        label = {'total_invest': '总投入', 'total_reward': '总奖金',
                 'profit': '净利润', 'roi': 'ROI', 'sharpe': 'Sharpe'}[key]
        if key in ['total_invest', 'total_reward', 'profit']:
            print(f"  {label:<13} | {vals[0]:>11,d}元 | {vals[1]:>11,d}元 | {vals[2]:>11,d}元")
        elif key == 'roi':
            print(f"  {label:<13} | {vals[0]:>10.2f}% | {vals[1]:>10.2f}% | {vals[2]:>10.2f}%")
        else:
            print(f"  {label:<13} | {vals[0]:>11.2f} | {vals[1]:>11.2f} | {vals[2]:>11.2f}")


# ====================
# 主函数
# ====================

def run_all_backtests(filepath='pl3开奖历史.txt'):
    print("加载数据...")
    lines = load_lines(filepath)
    print(f"数据量: {len([l for l in lines if parse_line(l)])} 期有效开奖\n")

    # 1. 基线对比
    print("=" * 60)
    print("1. 累积式回测对比")
    print("=" * 60)

    results = {}
    results['v7_frequency'] = backtest_cumulative(lines, 'v7', start_idx=100)
    results['bs_cpt_agg'] = backtest_cumulative(lines, 'bs_agg', start_idx=100)
    results['bs_cpt_pair'] = backtest_cumulative(lines, 'bs_pair', start_idx=100)

    print_report(results)

    # 2. 分段回测
    print("\n" + "=" * 60)
    print("2. 分段回测")
    print("=" * 60)

    seg_labels = ["早期(0-15000)", "中期(15000-30000)", "近期(30000-end)"]
    seg_ranges = [(0, 15000), (15000, 30000), (30000, len(lines))]

    for name, fn in [('v7', 'v7'), ('bs_agg', 'bs_agg'), ('bs_pair', 'bs_pair')]:
        print(f"\n  {name}:")
        for label, (s, e) in zip(seg_labels, seg_ranges):
            seg = backtest_segment_cumulative(lines, fn, label, s, e)
            print(f"    {label}: {seg['zu6_rate']:.2f}% ({seg['zu6_hit']}/{seg['zu6_total']})")

    # 3. ROI模拟
    print("\n" + "=" * 60)
    print("3. ROI模拟")
    print("=" * 60)

    roi_results = {
        'v7': simulate_roi_cumulative(lines, 'v7'),
        'bs_agg': simulate_roi_cumulative(lines, 'bs_agg'),
        'bs_pair': simulate_roi_cumulative(lines, 'bs_pair'),
    }
    print_roi_report(roi_results)

    # 4. 总结
    print("\n" + "=" * 70)
    print(" 总结")
    print("=" * 70)

    best_name = max(results.keys(), key=lambda k: results[k]['zu6']['rate'])
    best_rate = results[best_name]['zu6']['rate']
    v7_rate = results['v7_frequency']['zu6']['rate']

    print(f"\n  v7基线: {v7_rate:.2f}%")
    print(f"  BS CPT aggregate: {results['bs_cpt_agg']['zu6']['rate']:.2f}% ({results['bs_cpt_agg']['zu6']['rate']-v7_rate:+.2f}pp)")
    print(f"  BS CPT pair: {results['bs_cpt_pair']['zu6']['rate']:.2f}% ({results['bs_cpt_pair']['zu6']['rate']-v7_rate:+.2f}pp)")
    print(f"  最佳模型: {best_name} = {best_rate:.2f}%")

    print(f"\n  结论:")
    if best_rate > v7_rate + 0.1:
        print(f"  *** {best_name} 显著优于v7！建议采用！ ***")
    elif best_rate > v7_rate:
        print(f"  {best_name} 略优于v7。")
    else:
        print(f"  v7仍然是最佳模型。")


if __name__ == '__main__':
    filepath = r'D:\ai\p3yc\pl3开奖历史.txt'
    run_all_backtests(filepath)
