# -*- coding: utf-8 -*-
"""
backtest_v6 — v6模型完整回测框架

回测维度：
1. 全量回测：所有历史数据
2. 分段回测：按时间段划分
3. 近期回测：最近30/50/100期
4. 对比实验：v5 vs v6 各参数组合
5. 命中分布分析：0/1/2/3位命中统计
6. 收益模拟：基于命中率的投注收益
"""
from collections import Counter
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from predictor_v6 import predict_6nums, classify_type, CURRENT_PARAMS


# ====================
# 工具函数
# ====================

def parse_line(line):
    """解析一行开奖数据，返回 [百位, 十位, 个位] 或 None"""
    parts = line.strip().split()
    if len(parts) >= 5:
        return [parts[2], parts[3], parts[4]]
    return None


def load_lines(filepath):
    """加载历史数据文件"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.readlines()


# ====================
# 核心回测函数
# ====================

def backtest_full(lines, start_idx=100):
    """
    全量滚动回测

    从start_idx期开始，逐期用之前数据预测下一期
    返回详细的命中统计
    """
    zu6_hit = 0
    zu6_total = 0
    zu3_hit = 0
    zu3_total = 0
    hit_dist = {0: 0, 1: 0, 2: 0, 3: 0}
    results = []

    for i in range(start_idx, len(lines) - 1):
        pred = predict_6nums(lines, i)
        pred_nums = pred['nums']
        pred_set = set(pred_nums)

        actual = parse_line(lines[i + 1])
        if not actual:
            continue

        ctype = classify_type(actual)
        matched = len(set(actual) & pred_set)

        # 命中分布
        hit_dist[matched] = hit_dist.get(matched, 0) + 1

        # 组六/组三判定
        if ctype == 'zu6':
            zu6_total += 1
            if set(actual).issubset(pred_set):
                zu6_hit += 1
        elif ctype == 'zu3':
            zu3_total += 1
            if len(set(actual) & pred_set) >= 2:
                zu3_hit += 1

        results.append({
            'issue': lines[i + 1].strip().split()[0],
            'number': ''.join(actual),
            'type': ctype,
            'pred': pred_nums,
            'matched': matched,
            'hit': matched == 3,
        })

    return {
        'zu6': {'hit': zu6_hit, 'total': zu6_total,
                'rate': zu6_hit / zu6_total * 100 if zu6_total else 0},
        'zu3': {'hit': zu3_hit, 'total': zu3_total,
                'rate': zu3_hit / zu3_total * 100 if zu3_total else 0},
        'hit_dist': hit_dist,
        'results': results,
    }


def backtest_segment(lines, start, end, start_idx=100):
    """分段回测"""
    segment_lines = lines[start:end]
    if not segment_lines:
        return None

    zu6_hit = 0
    zu6_total = 0
    zu3_hit = 0
    zu3_total = 0
    hit_dist = {0: 0, 1: 0, 2: 0, 3: 0}

    for local_i in range(max(start_idx - start, 0), len(segment_lines) - 1):
        global_i = start + local_i
        if global_i >= len(lines) - 1:
            break

        pred = predict_6nums(lines, global_i)
        pred_set = set(pred['nums'])
        actual = parse_line(lines[global_i + 1])
        if not actual:
            continue

        ctype = classify_type(actual)
        matched = len(set(actual) & pred_set)
        hit_dist[matched] = hit_dist.get(matched, 0) + 1

        if ctype == 'zu6':
            zu6_total += 1
            if set(actual).issubset(pred_set):
                zu6_hit += 1
        elif ctype == 'zu3':
            zu3_total += 1
            if len(set(actual) & pred_set) >= 2:
                zu3_hit += 1

    return {
        'zu6': {'hit': zu6_hit, 'total': zu6_total,
                'rate': zu6_hit / zu6_total * 100 if zu6_total else 0},
        'zu3': {'hit': zu3_hit, 'total': zu3_total,
                'rate': zu3_hit / zu3_total * 100 if zu3_total else 0},
        'hit_dist': hit_dist,
    }


def backtest_recent(lines, n=30):
    """最近N期回测"""
    zu6_hit = 0
    zu6_total = 0
    zu3_hit = 0
    zu3_total = 0
    details = []

    start = len(lines) - n - 1
    for i in range(max(100, start), len(lines) - 1):
        pred = predict_6nums(lines, i)
        pred_set = set(pred['nums'])
        actual = parse_line(lines[i + 1])
        if not actual:
            continue

        ctype = classify_type(actual)
        matched = len(set(actual) & pred_set)

        if ctype == 'zu6':
            zu6_total += 1
            if set(actual).issubset(pred_set):
                zu6_hit += 1
        elif ctype == 'zu3':
            zu3_total += 1
            if len(set(actual) & pred_set) >= 2:
                zu3_hit += 1

        details.append({
            'issue': lines[i + 1].strip().split()[0],
            'number': ''.join(actual),
            'type': ctype,
            'pred': pred['nums'],
            'matched': matched,
        })

    return {
        'zu6': {'hit': zu6_hit, 'total': zu6_total,
                'rate': zu6_hit / zu6_total * 100 if zu6_total else 0},
        'zu3': {'hit': zu3_hit, 'total': zu3_total,
                'rate': zu3_hit / zu3_total * 100 if zu3_total else 0},
        'details': details[-n:],
    }


# ====================
# 对比实验
# ====================

def compare_strategies(lines, strategies):
    """
    多策略对比回测

    strategies: {name: get_pred_fn}
    get_pred_fn(lines, idx) -> [6个数字]
    """
    results = {}

    for name, get_pred in strategies.items():
        zu6_hit = 0
        zu6_total = 0
        zu3_hit = 0
        zu3_total = 0
        hit_dist = {0: 0, 1: 0, 2: 0, 3: 0}

        for i in range(100, len(lines) - 1):
            pred_nums = get_pred(lines, i)
            pred_set = set(pred_nums)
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
            elif ctype == 'zu3':
                zu3_total += 1
                if len(set(actual) & pred_set) >= 2:
                    zu3_hit += 1

        results[name] = {
            'zu6': {'hit': zu6_hit, 'total': zu6_total,
                    'rate': zu6_hit / zu6_total * 100 if zu6_total else 0},
            'zu3': {'hit': zu3_hit, 'total': zu3_total,
                    'rate': zu3_hit / zu3_total * 100 if zu3_total else 0},
            'hit_dist': hit_dist,
        }

    return results


# ====================
# 收益模拟
# ====================

def simulate_profit(lines, get_pred_fn, group6_bet=1, group3_bet=0):
    """
    模拟投注收益

    参数:
        lines: 历史数据
        get_pred_fn: 预测函数
        group6_bet: 每期组六复式投注注数
        group3_bet: 每期组三复式投注注数

    返回:
        {'total_invest': int, 'total_reward': int, 'profit': int,
         'hit_rate': float, 'details': [...]}
    """
    total_invest = 0
    total_reward = 0
    details = []

    for i in range(100, len(lines) - 1):
        pred_nums = get_pred_fn(lines, i)
        actual = parse_line(lines[i + 1])
        if not actual:
            continue

        ctype = classify_type(actual)
        pred_set = set(pred_nums)
        matched = len(set(actual) & pred_set)

        # 投注成本
        if group6_bet > 0:
            total_invest += group6_bet * 2
        if group3_bet > 0:
            total_invest += group3_bet * 2

        # 奖金计算
        if ctype == 'zu6' and set(actual).issubset(pred_set):
            reward = group6_bet * 173
            total_reward += reward
        elif ctype == 'zu3' and len(set(actual) & pred_set) >= 2:
            reward = group3_bet * 346
            total_reward += reward

        details.append({
            'issue': lines[i + 1].strip().split()[0],
            'number': ''.join(actual),
            'type': ctype,
            'pred': pred_nums,
            'matched': matched,
            'invest': (group6_bet + group3_bet) * 2,
            'reward': total_reward if (ctype == 'zu6' and set(actual).issubset(pred_set)) or
                                      (ctype == 'zu3' and len(set(actual) & pred_set) >= 2) else 0,
        })

    return {
        'total_invest': total_invest,
        'total_reward': total_reward,
        'profit': total_reward - total_invest,
        'hit_rate': total_reward / (group6_bet * 173 + group3_bet * 346) * 100
                    if (group6_bet + group3_bet) > 0 else 0,
        'roi': total_reward / total_invest - 1 if total_invest > 0 else 0,
        'details': details[-30:],  # 最近30期详情
    }


# ====================
# 打印输出
# ====================

def print_full_report(result, title="全量回测"):
    """打印完整回测报告"""
    print("=" * 60)
    print(" %s" % title)
    print("=" * 60)

    zu6 = result['zu6']
    zu3 = result['zu3']
    hd = result['hit_dist']

    print("\n【组六】(3个不同数字)")
    print("  期数: %d" % zu6['total'])
    print("  命中: %d" % zu6['hit'])
    print("  命中率: %.2f%% (理论基准: 16.67%%)" % zu6['rate'])

    print("\n【组三】(2个相同数字)")
    print("  期数: %d" % zu3['total'])
    print("  覆盖: %d" % zu3['hit'])
    print("  覆盖率: %.2f%%" % zu3['rate'])

    print("\n【命中分布】")
    total = sum(hd.values())
    for k in [0, 1, 2, 3]:
        cnt = hd.get(k, 0)
        rate = cnt / total * 100 if total else 0
        theory = {0: 3.33, 1: 30.00, 2: 50.00, 3: 16.67}.get(k, 0)
        marker = " <--" if k == 3 and rate > theory else ""
        print("  命中%d个: %d/%d = %.2f%% (理论%.2f%%%s)" % (
            k, cnt, total, rate, theory, marker))


def print_comparison(results):
    """打印多策略对比表"""
    print("\n" + "=" * 70)
    print(" 策略对比")
    print("=" * 70)

    header = "{:<25} {:>10} {:>10} {:>10} {:>10}".format(
        "策略", "组六率%", "组三率%", "命中3", "命中0")
    print(header)
    print("-" * 70)

    for name, r in sorted(results.items(), key=lambda x: x[1]['zu6']['rate'], reverse=True):
        zu6_r = r['zu6']['rate']
        zu3_r = r['zu3']['rate']
        h3 = r['hit_dist'].get(3, 0)
        h0 = r['hit_dist'].get(0, 0)
        total = sum(r['hit_dist'].values())
        print("{:<25} {:>9.2f}% {:>9.2f}% {:>10d} {:>10d}".format(
            name, zu6_r, zu3_r, h3, h0))

    print("-" * 70)
    print("  理论随机基准: 组六16.67%, 命中3=16.67%, 命中0=3.33%")


def print_segment_report(segments):
    """打印分段回测报告"""
    print("\n" + "=" * 60)
    print(" 分段回测")
    print("=" * 60)
    print("{:<15} {:>10} {:>10} {:>10}".format(
        "时间段", "组六率%", "组三率%", "总期数"))
    print("-" * 55)

    total_zu6 = 0
    total_zu6_hit = 0
    total_zu3 = 0
    total_zu3_hit = 0

    for label, r in segments.items():
        if not r:
            continue
        zu6_t = r['zu6']['total']
        zu3_t = r['zu3']['total']
        total_zu6 += zu6_t
        total_zu6_hit += r['zu6']['hit']
        total_zu3 += zu3_t
        total_zu3_hit += r['zu3']['hit']
        print("{:<15} {:>9.2f}% {:>9.2f}% {:>10d}".format(
            label, r['zu6']['rate'], r['zu3']['rate'], zu6_t + zu3_t))

    overall_z6 = total_zu6_hit / total_zu6 * 100 if total_zu6 else 0
    overall_z3 = total_zu3_hit / total_zu3 * 100 if total_zu3 else 0
    print("-" * 55)
    print("{:<15} {:>9.2f}% {:>9.2f}%".format("综合", overall_z6, overall_z3))


def print_profit_report(profit_result, title="收益模拟"):
    """打印收益模拟报告"""
    print("\n" + "=" * 60)
    print(" %s" % title)
    print("=" * 60)
    print(" 总投入:     ¥%d" % profit_result['total_invest'])
    print(" 总奖金:     ¥%d" % profit_result['total_reward'])
    print(" 净利润:     ¥%d" % profit_result['profit'])
    print(" ROI:        %.2f%%" % (profit_result['roi'] * 100))
    print(" 中奖期数:   %d期" % profit_result['hit_rate'])


# ====================
# 主函数
# ====================

def run_all_backtests(filepath='pl3开奖历史.txt'):
    """运行全部回测"""
    lines = load_lines(filepath)
    print("加载数据: %d 期" % len(lines))
    print()

    # 1. v6全量回测
    result = backtest_full(lines)
    print_full_report(result, "v6 全量回测 (从第100期开始)")

    # 2. 分段回测
    segments = {
        "早期(0-2000)": backtest_segment(lines, 0, 2000),
        "中期1(2000-4000)": backtest_segment(lines, 2000, 4000),
        "中期2(4000-6000)": backtest_segment(lines, 4000, 6000),
        "近期(6000-end)": backtest_segment(lines, 6000, len(lines)),
    }
    print_segment_report(segments)

    # 3. 近期回测
    for n in [30, 50, 100]:
        recent = backtest_recent(lines, n)
        print("\n--- 最近%d期 ---" % n)
        print("  组六: %.2f%% (%d/%d)" % (recent['zu6']['rate'],
                                        recent['zu6']['hit'], recent['zu6']['total']))
        print("  组三: %.2f%% (%d/%d)" % (recent['zu3']['rate'],
                                        recent['zu3']['hit'], recent['zu3']['total']))

    # 4. 策略对比
    from predictor_v5 import predict_6nums as predict_v5

    def get_pred_v5(lines, idx):
        return predict_v5(lines, idx)['nums']

    def get_pred_50(lines, idx):
        all_d = ''
        for l in lines[idx-50:idx]:
            p = parse_line(l)
            if p: all_d += ''.join(p)
        return [d for d, _ in Counter(all_d).most_common(6)]

    def get_pred_200(lines, idx):
        all_d = ''
        for l in lines[idx-200:idx]:
            p = parse_line(l)
            if p: all_d += ''.join(p)
        return [d for d, _ in Counter(all_d).most_common(6)]

    strategies = {
        'v6(20+50+贝叶斯)': lambda l, i: predict_6nums(l, i)['nums'],
        'v5默认': get_pred_v5,
        '50期单窗口': get_pred_50,
        '200期单窗口': get_pred_200,
    }

    comparison = compare_strategies(lines, strategies)
    print_comparison(comparison)

    # 5. 收益模拟
    profit_v6 = simulate_profit(lines, lambda l, i: predict_6nums(l, i)['nums'],
                                group6_bet=1)
    profit_v5 = simulate_profit(lines, get_pred_v5, group6_bet=1)
    profit_50 = simulate_profit(lines, get_pred_50, group6_bet=1)

    print("\n" + "=" * 60)
    print(" 收益模拟对比 (每期组六复式1注)")
    print("=" * 60)
    for name, pr in [('v6', profit_v6), ('v5', profit_v5), ('50期', profit_50)]:
        print("  %s: 投入%d元, 奖金%d元, 利润%d元, ROI=%.2f%%" % (
            name, pr['total_invest'], pr['total_reward'],
            pr['profit'], pr['roi'] * 100))

    return result, comparison


if __name__ == '__main__':
    filepath = r'D:\ai\p3yc\pl3开奖历史.txt'
    run_all_backtests(filepath)
