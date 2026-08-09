# -*- coding: utf-8 -*-
"""
backtest_v8.py — v8模型完整回测框架

对比以下模型：
1. v7频率 (baseline)
2. BS CPT aggregate
3. BS CPT last-2-draws
4. v8融合模型

使用统一的滚动回测方法，确保公平比较。
"""
from collections import Counter, defaultdict
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from predictor_v7 import predict_6nums as predict_v7
from predictor_v8 import (
    predict_6nums as predict_v8,
    _extract_digits,
    bs_pat,
    build_bs_cpt,
    build_pair_bs_cpt,
    probs_from_cpt,
    top6_from_probs,
    CURRENT_PARAMS as V8_PARAMS,
)


# ====================
# 工具函数
# ====================

def parse_line(line):
    """解析一行开奖数据，返回 [百位, 十位, 个位] 或 None"""
    parts = line.strip().split()
    if len(parts) >= 5:
        return [int(parts[2]), int(parts[3]), int(parts[4])]
    return None


def load_lines(filepath):
    """加载历史数据文件"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.readlines()


def classify_type(digits):
    """判断开奖类型"""
    c = Counter(digits)
    counts = sorted(c.values(), reverse=True)
    if counts[0] == 3:
        return 'baozi'
    elif counts[0] == 2:
        return 'zu3'
    else:
        return 'zu6'


def predict_bs_cpt_agg(lines, i):
    """BS CPT aggregate预测"""
    # 解析最近200期用于CPT
    parse_count = min(200, i)
    if parse_count < 10:
        return predict_v7(lines, i)  # 数据不足退回v7

    recent_parsed = []
    for j in range(max(0, i - parse_count), i):
        digits = _extract_digits(lines[j])
        if digits:
            recent_parsed.append(digits)

    if len(recent_parsed) < 10:
        return predict_v7(lines, i)

    bs_cpt, bs_tot = build_bs_cpt(recent_parsed, len(recent_parsed))

    curr_pat = bs_pat(tuple(recent_parsed[-1]))
    probs = probs_from_cpt(bs_cpt, bs_tot, curr_pat)
    top6 = top6_from_probs(probs)

    return {
        'nums': list(top6) + [d for d in range(10) if d not in top6],
        'scores': probs,
        'ranked': sorted(probs.items(), key=lambda x: x[1], reverse=True),
        'confidence': probs.get(list(top6)[0], 1.0),
        'zu_liu_rate': 0,
        'zu_san_rate': 0,
    }


def predict_bs_cpt_pair(lines, i):
    """BS CPT last-2-draws预测"""
    parse_count = min(200, i)
    if parse_count < 10:
        return predict_v7(lines, i)

    recent_parsed = []
    for j in range(max(0, i - parse_count), i):
        digits = _extract_digits(lines[j])
        if digits:
            recent_parsed.append(digits)

    if len(recent_parsed) < 10:
        return predict_v7(lines, i)

    pair_cpt, pair_tot = build_pair_bs_cpt(recent_parsed, len(recent_parsed))
    bs_min = 10

    prev_pat = bs_pat(tuple(recent_parsed[-2])) if len(recent_parsed) >= 2 else bs_pat(tuple(recent_parsed[-1]))
    curr_pat = bs_pat(tuple(recent_parsed[-1]))
    pat = (prev_pat, curr_pat)

    total = pair_tot.get(pat, 0)
    if total < bs_min:
        pat_s = curr_pat
        bs_cpt, bs_tot = build_bs_cpt(recent_parsed, len(recent_parsed))
        probs = probs_from_cpt(bs_cpt, bs_tot, pat_s)
    else:
        probs = probs_from_cpt(pair_cpt, pair_tot, pat)

    top6 = top6_from_probs(probs)

    return {
        'nums': list(top6) + [d for d in range(10) if d not in top6],
        'scores': probs,
        'ranked': sorted(probs.items(), key=lambda x: x[1], reverse=True),
        'confidence': probs.get(list(top6)[0], 1.0),
        'zu_liu_rate': 0,
        'zu_san_rate': 0,
    }


# ====================
# 核心回测函数
# ====================

def backtest_model(lines, predict_fn, start_idx=60):
    """
    单模型滚动回测

    Returns:
        {'zu6': {'hit': int, 'total': int, 'rate': float},
         'hit_dist': {0,1,2,3}: count}
    """
    zu6_hit = 0
    zu6_total = 0
    hit_dist = {0: 0, 1: 0, 2: 0, 3: 0}

    for i in range(start_idx, len(lines) - 1):
        pred = predict_fn(lines, i)
        pred_nums = pred['nums']
        # 兼容字符串和整数
        pred_set = set(int(d) if isinstance(d, str) else d for d in pred_nums[:6])

        actual = parse_line(lines[i + 1])
        if not actual:
            continue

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


def backtest_segment(lines, predict_fn, label, seg_start, seg_end, start_idx=60):
    """分段回测"""
    zu6_hit = 0
    zu6_total = 0

    for global_i in range(seg_start + max(start_idx, 0), seg_end):
        if global_i >= len(lines) - 1:
            break

        pred = predict_fn(lines, global_i)
        pred_set = set(int(d) if isinstance(d, str) else d for d in pred['nums'][:6])
        actual = parse_line(lines[global_i + 1])
        if not actual:
            continue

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


def simulate_roi(lines, predict_fn, bet_cost=40, reward=173, start_idx=60):
    """模拟投注收益"""
    total_invest = 0
    total_reward = 0
    daily_pnl = []

    for i in range(start_idx, len(lines) - 1):
        pred = predict_fn(lines, i)
        actual = parse_line(lines[i + 1])
        if not actual:
            continue

        ctype = classify_type(actual)
        pred_set = set(int(d) if isinstance(d, str) else d for d in pred['nums'][:6])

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
# 打印输出
# ====================

def print_comparison_report(results):
    """打印多模型对比报告"""
    print("\n" + "=" * 70)
    print("  多模型回测对比")
    print("=" * 70)

    labels = list(results.keys())
    print(f"\n{'模型':<25} | {'命中率':>8} | {'命中数':>8} | {'总期数':>8}")
    print("  " + "-" * 55)

    baseline_rate = results.get('v7_frequency', {}).get('zu6', {}).get('rate', 0)

    for name, result in results.items():
        zu6 = result['zu6']
        delta = zu6['rate'] - baseline_rate
        marker = ' <-- 最佳' if zu6['rate'] == max(r['zu6']['rate'] for r in results.values()) else ''
        print(f"  {name:<23} | {zu6['rate']:>7.2f}% | {zu6['hit']:>8d} | {zu6['total']:>8d}  {delta:>+6.2f}{marker}")

    # 命中分布
    print(f"\n{'模型':<25} | {'命中0':>8} | {'命中1':>8} | {'命中2':>8} | {'命中3':>8}")
    print("  " + "-" * 60)
    for name, result in results.items():
        hd = result['hit_dist']
        print(f"  {name:<23} | {hd.get(0,0):>8d} | {hd.get(1,0):>8d} | {hd.get(2,0):>8d} | {hd.get(3,0):>8d}")


def print_segment_report(segments):
    """打印分段对比报告"""
    print("\n" + "=" * 70)
    print(" 分段回测对比")
    print("=" * 70)

    seg_names = list(segments['v7'].keys())
    print(f"\n{'时段':<15} | {'v7':>8} | {'BS CPT agg':>10} | {'BS CPT pair':>11}")
    print("  " + "-" * 60)

    for seg_name in seg_names:
        vals = [segments[s][seg_name]['zu6_rate'] for s in ['v7', 'bs_agg', 'bs_pair']]
        print(f"  {seg_name:<13} | {vals[0]:>7.2f}% | {vals[1]:>9.2f}% | {vals[2]:>10.2f}%")


def print_roi_report(results):
    """打印ROI对比报告"""
    print("\n" + "=" * 70)
    print(" ROI模拟对比 (每期组六复式40元)")
    print("=" * 70)

    print(f"\n{'指标':<20} | {'v7':>12} | {'BS CPT pair':>12}")
    print("  " + "-" * 48)

    for key in ['total_invest', 'total_reward', 'profit', 'roi', 'sharpe']:
        v7_val = results['v7'].get(key, 0)
        bs_val = results['bs_pair'].get(key, 0)
        label = {'total_invest': '总投入', 'total_reward': '总奖金',
                 'profit': '净利润', 'roi': 'ROI', 'sharpe': 'Sharpe'}[key]
        if key in ['total_invest', 'total_reward', 'profit']:
            print(f"  {label:<18} | {v7_val:>11,d}元 | {bs_val:>11,d}元")
        elif key == 'roi':
            print(f"  {label:<18} | {v7_val:>10.2f}% | {bs_val:>10.2f}%")
        else:
            print(f"  {label:<18} | {v7_val:>11.2f} | {bs_val:>11.2f}")


# ====================
# 主函数
# ====================

def run_all_backtests(filepath='pl3开奖历史.txt'):
    """运行全部回测"""
    print("加载数据...")
    lines = load_lines(filepath)
    print(f"数据量: {len(lines)} 期\n")

    # 1. 基线对比
    print("=" * 60)
    print("1. 多模型回测对比")
    print("=" * 60)

    results = {}
    results['v7'] = backtest_model(lines, predict_v7, start_idx=60)
    results['bs_agg'] = backtest_model(lines, predict_bs_cpt_agg, start_idx=60)
    results['bs_pair'] = backtest_model(lines, predict_bs_cpt_pair, start_idx=60)

    # v8融合模型
    v8_params_backup = dict(V8_PARAMS)
    V8_PARAMS['use_bs_cpt'] = True
    V8_PARAMS['use_pair_bs'] = True
    V8_PARAMS['blend_weight'] = 0.5
    results['v8'] = backtest_model(lines, predict_v8, start_idx=60)
    # 恢复
    V8_PARAMS.update(v8_params_backup)

    report = {}
    for name, res in results.items():
        report[name] = {'zu6': res['zu6'], 'hit_dist': res['hit_dist']}
    print_comparison_report(report)

    # 2. 分段回测
    print("\n" + "=" * 60)
    print("2. 分段回测")
    print("=" * 60)

    seg_labels = ["早期(0-10000)", "中期(10000-30000)", "近期(30000-end)"]
    seg_ranges = [(0, 10000), (10000, 30000), (30000, len(lines))]

    segments = {}
    for name, fn in [('v7', predict_v7), ('bs_agg', predict_bs_cpt_agg),
                      ('bs_pair', predict_bs_cpt_pair)]:
        segments[name] = {}
        for label, (s, e) in zip(seg_labels, seg_ranges):
            segments[name][label] = backtest_segment(lines, fn, label, s, e)

    print_segment_report(segments)

    # 3. ROI模拟
    print("\n" + "=" * 60)
    print("3. ROI模拟")
    print("=" * 60)

    roi_results = {
        'v7': simulate_roi(lines, predict_v7),
        'bs_pair': simulate_roi(lines, predict_bs_cpt_pair),
    }
    print_roi_report(roi_results)

    # 4. 总结
    print("\n" + "=" * 70)
    print(" 总结")
    print("=" * 70)

    best_name = max(report.keys(), key=lambda k: report[k]['zu6']['rate'])
    best_rate = report[best_name]['zu6']['rate']
    v7_rate = report['v7']['zu6']['rate']

    print(f"\n  v7基线: {v7_rate:.2f}%")
    print(f"  最佳模型: {best_name} = {best_rate:.2f}% (+{best_rate - v7_rate:+.2f}pp)")
    print(f"\n  结论:")
    if best_rate > v7_rate + 0.1:
        print(f"  *** {best_name} 显著优于v7，建议采用！ ***")
    elif best_rate > v7_rate:
        print(f"  {best_name} 略优于v7，提升幅度较小。")
    else:
        print(f"  v7仍然是最佳模型。")


if __name__ == '__main__':
    filepath = r'D:\ai\p3yc\pl3开奖历史.txt'
    run_all_backtests(filepath)
