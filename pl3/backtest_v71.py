# -*- coding: utf-8 -*-
"""
backtest_v71 — v7.1模型完整回测框架

回测目标：
1. 验证v7.1(遗漏值融合)是否优于v7基线
2. 扫描最优遗漏值权重
3. 分段验证稳定性
4. ROI模拟对比
"""
from collections import Counter
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from predictor_v7 import predict_6nums as predict_v7, _extract_digits as extract_v7
from predictor_v71 import predict_6nums as predict_v71, CURRENT_PARAMS as V71_PARAMS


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


# ====================
# 核心回测函数
# ====================

def backtest_model(lines, predict_fn, start_idx=60):
    """
    单模型滚动回测

    Returns:
        {'zu6': {'hit': int, 'total': int, 'rate': float},
         'hit_dist': {0,1,2,3}: count, 'results': [...]}
    """
    zu6_hit = 0
    zu6_total = 0
    hit_dist = {0: 0, 1: 0, 2: 0, 3: 0}
    results = []

    for i in range(start_idx, len(lines) - 1):
        pred = predict_fn(lines, i)
        pred_nums = pred['nums']
        # 兼容字符串和整数类型的数字
        pred_set = set(int(d) if isinstance(d, str) else d for d in pred_nums)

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

        results.append({
            'issue': lines[i + 1].strip().split()[0],
            'number': ''.join(str(d) for d in actual),
            'type': ctype,
            'pred': pred_nums,
            'matched': matched,
            'hit': matched == 3,
        })

    return {
        'zu6': {'hit': zu6_hit, 'total': zu6_total,
                'rate': zu6_hit / zu6_total * 100 if zu6_total else 0},
        'hit_dist': hit_dist,
        'results': results,
    }


def backtest_omit_weight_scan(lines, weights, start_idx=60):
    """
    遗漏值权重扫描

    Args:
        weights: list of omit_weight values to test

    Returns:
        list of dicts with weight, rate, hit info
    """
    results = []

    for w in weights:
        # 临时设置v7.1参数
        old_w = V71_PARAMS['omit_weight']
        V71_PARAMS['omit_weight'] = w

        result = backtest_model(lines, predict_v71, start_idx)
        results.append({
            'omit_weight': w,
            'zu6_rate': result['zu6']['rate'],
            'zu6_hit': result['zu6']['hit'],
            'zu6_total': result['zu6']['total'],
            'hit_dist': result['hit_dist'],
        })

        V71_PARAMS['omit_weight'] = old_w

    return results


def backtest_segment(lines, predict_fn, label, seg_start, seg_end, start_idx=60):
    """分段回测"""
    zu6_hit = 0
    zu6_total = 0

    for global_i in range(seg_start + max(start_idx, 0), seg_end):
        if global_i >= len(lines) - 1:
            break

        pred = predict_fn(lines, global_i)
        # 兼容字符串和整数类型的数字
        pred_set = set(int(d) if isinstance(d, str) else d for d in pred['nums'])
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
    """
    模拟投注收益

    Returns:
        {'total_invest': int, 'total_reward': int, 'profit': int,
         'roi': float, 'sharpe': float}
    """
    total_invest = 0
    total_reward = 0
    daily_pnl = []

    for i in range(start_idx, len(lines) - 1):
        pred = predict_fn(lines, i)
        actual = parse_line(lines[i + 1])
        if not actual:
            continue

        ctype = classify_type(actual)
        pred_set = set(pred['nums'])

        if ctype == 'zu6':
            total_invest += bet_cost
            if set(actual).issubset(pred_set):
                total_reward += reward
                pnl = reward - bet_cost
            else:
                pnl = -bet_cost
            daily_pnl.append(pnl)

    roi = total_reward / total_invest - 1 if total_invest > 0 else 0

    # Sharpe Ratio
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

def print_comparison_report(v7_result, v71_result):
    """打印v7 vs v7.1对比报告"""
    print("\n" + "=" * 70)
    print("  v7 vs v7.1 回测对比")
    print("=" * 70)

    zu6_v7 = v7_result['zu6']
    zu6_v71 = v71_result['zu6']

    print(f"\n{'指标':<20} {'v7':>12} {'v7.1':>12} {'变化':>12}")
    print("-" * 60)
    print(f"{'组六命中率':<20} {zu6_v7['rate']:>11.2f}% {zu6_v71['rate']:>11.2f}% {zu6_v71['rate']-zu6_v7['rate']:>+11.2f}%")
    print(f"{'组六命中数':<20} {zu6_v7['hit']:>12d} {zu6_v71['hit']:>12d} {zu6_v71['hit']-zu6_v7['hit']:>+11d}")
    print(f"{'组六总期数':<20} {zu6_v7['total']:>12d} {zu6_v71['total']:>12d} {'':>12}")

    print(f"\n{'命中分布':<20} {'v7':>12} {'v7.1':>12}")
    print("-" * 45)
    hd_v7 = v7_result['hit_dist']
    hd_v71 = v71_result['hit_dist']
    for k in [0, 1, 2, 3]:
        print(f"  命中{k}个: {hd_v7.get(k,0):>12d} {hd_v71.get(k,0):>12d}")


def print_omit_scan_report(scan_results, base_rate):
    """打印遗漏值权重扫描报告"""
    print("\n" + "=" * 60)
    print(" 遗漏值权重扫描")
    print("=" * 60)
    print(f"{'权重':>8} | {'命中率':>8} | {'命中数':>8} | {'变化':>8}")
    print("-" * 40)

    best_w = 0
    best_rate = 0
    for r in scan_results:
        diff = r['zu6_rate'] - base_rate
        marker = ' <-- 最佳' if r['omit_weight'] == best_w else ''
        print(f"{r['omit_weight']:>8.2f} | {r['zu6_rate']:>7.2f}% | {r['zu6_hit']:>8d} | {diff:>+7.2f}%{marker}")
        if r['zu6_rate'] > best_rate:
            best_rate = r['zu6_rate']
            best_w = r['omit_weight']

    print(f"\n最优权重: omit_weight={best_w:.2f}, 命中率={best_rate:.2f}%")


def print_segment_report(segments_v7, segments_v71):
    """打印分段对比报告"""
    print("\n" + "=" * 70)
    print(" 分段回测对比")
    print("=" * 70)
    print(f"{'时段':<15} {'v7命中率':>10} {'v7.1命中率':>10} {'变化':>10}")
    print("-" * 50)

    for i, seg in enumerate(segments_v7):
        v7_rate = seg['zu6_rate']
        v71_rate = segments_v71[i]['zu6_rate']
        diff = v71_rate - v7_rate
        print(f"{seg['label']:<15} {v7_rate:>9.2f}% {v71_rate:>9.2f}% {diff:>+9.2f}%")


def print_roi_report(invest_v7, invest_v71):
    """打印ROI对比报告"""
    print("\n" + "=" * 70)
    print(" ROI模拟对比 (每期组六复式40元)")
    print("=" * 70)

    print(f"\n{'指标':<20} {'v7':>12} {'v7.1':>12}")
    print("-" * 48)
    print(f"{'总投入':<20} {invest_v7['total_invest']:>11,d}元 {invest_v71['total_invest']:>11,d}元")
    print(f"{'总奖金':<20} {invest_v7['total_reward']:>11,d}元 {invest_v71['total_reward']:>11,d}元")
    print(f"{'净利润':<20} {invest_v7['profit']:>11,d}元 {invest_v71['profit']:>11,d}元")
    print(f"{'ROI':<20} {invest_v7['roi']:>10.2f}% {invest_v71['roi']:>10.2f}%")
    print(f"{'Sharpe Ratio':<20} {invest_v7['sharpe']:>11.2f} {invest_v71['sharpe']:>11.2f}")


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
    print("1. v7 vs v7.1 基线对比")
    print("=" * 60)
    v7_result = backtest_model(lines, predict_v7)
    v71_result = backtest_model(lines, predict_v71)
    print_comparison_report(v7_result, v71_result)

    base_rate = v7_result['zu6']['rate']

    # 2. 权重扫描
    print("\n" + "=" * 60)
    print("2. 遗漏值权重扫描")
    print("=" * 60)
    weights_to_test = [0, 0.02, 0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.3, 0.5]
    scan_results = backtest_omit_weight_scan(lines, weights_to_test)
    print_omit_scan_report(scan_results, base_rate)

    # 3. 分段回测
    print("\n" + "=" * 60)
    print("3. 分段回测")
    print("=" * 60)
    segments_v7 = [
        backtest_segment(lines, predict_v7, "早期(0-10000)", 0, 10000),
        backtest_segment(lines, predict_v7, "中期(10000-30000)", 10000, 30000),
        backtest_segment(lines, predict_v7, "近期(30000-end)", 30000, len(lines)),
    ]
    segments_v71 = [
        backtest_segment(lines, predict_v71, "早期(0-10000)", 0, 10000),
        backtest_segment(lines, predict_v71, "中期(10000-30000)", 10000, 30000),
        backtest_segment(lines, predict_v71, "近期(30000-end)", 30000, len(lines)),
    ]
    print_segment_report(segments_v7, segments_v71)

    # 4. ROI模拟
    print("\n" + "=" * 60)
    print("4. ROI模拟")
    print("=" * 60)
    invest_v7 = simulate_roi(lines, predict_v7)
    invest_v71 = simulate_roi(lines, predict_v71)
    print_roi_report(invest_v7, invest_v71)

    # 5. 总结
    print("\n" + "=" * 70)
    print(" 总结")
    print("=" * 70)
    improvement = v71_result['zu6']['rate'] - base_rate
    print(f"v7.1 相比 v7 组六命中率提升: {improvement:+.2f}%")
    if improvement > 0:
        print("结论: v7.1 有效！遗漏值回补效应被成功利用。")
    else:
        print("结论: v7.1 未超越v7，需调整omit_weight参数。")


if __name__ == '__main__':
    filepath = r'D:\ai\p3yc\pl3开奖历史.txt'
    run_all_backtests(filepath)
