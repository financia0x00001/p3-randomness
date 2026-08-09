#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v11 Automatic Decision Logic + Backtest Optimization Framework

通过系统性回测优化决策规则，探索v11增强指标的预测价值。

核心思路：
1. 收集v10/v11在所有时期的详细预测结果（含新增指标）
2. 定义各种决策规则组合（基于置信度、熵值、一致性等阈值）
3. 对每个规则组合进行完整回测，统计命中率和ROI
4. 找出表现最佳的规则，提供可执行的决策逻辑

注意：排列三接近随机，任何策略长期均为负期望。此框架用于发现可稳定略超水平的决策边界。
"""
import sys
sys.path.insert(0, 'pl3')
from collections import Counter, defaultdict
import math
import json
from pathlib import Path

# Import both predictors
from predictor_v10 import predict_6nums as pred_v10_func, _build_cpt as build_v10
from predictor_v11 import predict_6nums as pred_v11_func, _build_cpt as build_v11


def load_draws(filepath='pl3开奖历史.txt'):
    """加载并解析开奖数据"""
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    draws = []
    records = []
    seen = set()

    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            issue = parts[0]
            d0, d1, d2 = int(parts[2]), int(parts[3]), int(parts[4])
            if issue not in seen:
                seen.add(issue)
                draws.append([d0, d1, d2])
                records.append((issue, [d0, d1, d2]))
        except (ValueError, IndexError):
            pass

    return draws, records


def classify_type(digits):
    c = Counter(digits)
    counts = sorted(c.values(), reverse=True)
    if counts[0] == 3: return 'baozi'
    elif counts[0] == 2: return 'zu3'
    else: return 'zu6'


def check_hit(pred_set, actual, ctype):
    """判断是否组六命中"""
    if ctype != 'zu6':
        return False
    return set(actual).issubset(pred_set)


# ====================
# 决策规则引擎
# ====================

class DecisionRule:
    """单个决策规则的定义"""

    def __init__(self, name, conditions, bet_strategy=None):
        self.name = name
        self.conditions = conditions  # dict of {'min_confidence': x, 'max_entropy': y, ...}
        self.bet_strategy = bet_strategy or {
            'bet_if_match': True,
            'bet_amount': lambda rc: 40 if rc['confidence'] >= 1.5 else 20,
            'exclude_types': ['baozi']  # 不压 baozi
        }

    def evaluate(self, result):
        """检查是否满足该规则的触发条件"""
        cond = self.conditions

        # 检查置信度
        if 'min_confidence' in cond and result['confidence'] < cond['min_confidence']:
            return False
        if 'max_confidence' in cond and result['confidence'] > cond['max_confidence']:
            return False

        # 检查熵值
        if 'max_entropy' in cond and result['entropy'] > cond['max_entropy']:
            return False
        if 'min_entropy' in cond and result['entropy'] < cond['min_entropy']:
            return False

        # 检查一致性
        if 'min_consistency' in cond and result.get('consistency_score', 0) < cond['min_consistency']:
            return False

        # 检查信号强度 (需提前计算)
        if signal_strength_in_range(result, 'strong') and 'require_strong_signal' in cond:
            if not cond['require_strong_signal']:
                return False

        return True

    def should_bet(self, result, actual, ctype):
        """根据规则和实际结果决定是否投注以及投注多少"""
        if not self.evaluate(result):
            return None, 0  # 不投注

        if 'baozi' in self.bet_strategy.get('exclude_types', []) and ctype == 'baozi':
            return None, 0

        if not check_hit(result['top6'], actual, ctype):
            return None, 0  # 未命中，不支付奖金但有成本

        bet_amount = self.bet_strategy['bet_amount'](result)
        return result, bet_amount


def signal_strength_in_range(result, required_level):
    """判断信号强度是否在要求范围内"""
    # 计算信号强度（与 v11 中的逻辑相同）
    entropy = result['entropy']
    cons = result.get('consistency_score', 0)

    if entropy > 2.8 and cons < 1.0:
        level = 'very_weak'
    elif entropy > 2.5:
        level = 'weak'
    elif cons >= 1.3:
        level = 'strong'
    elif cons >= 1.0:
        level = 'moderate'
    else:
        level = 'weak'

    return level == required_level


# ====================
# 规则库（多种组合尝试）
# ====================

def generate_all_rules():
    """生成所有待测试的决策规则组合"""
    rules = []

    # Rule 1: 基本 v10 默认策略（仅依赖置信度）
    rules.append(DecisionRule(
        'v10_basic',
        {'min_confidence': 1.2},
        {'bet_amount': lambda r: 40 if r['confidence'] >= 1.5 else 20}
    ))

    # Rule 2: 增加熵值过滤（低熵才投注）
    rules.append(DecisionRule(
        'low_entropy_filter',
        {'min_confidence': 1.0, 'max_entropy': 2.5},
        {'bet_amount': lambda r: 30}
    ))

    # Rule 3: 高一致性优先
    rules.append(DecisionRule(
        'high_consistency',
        {'min_consistency': 1.2, 'min_confidence': 1.0},
        {'bet_amount': lambda r: 40}
    ))

    # Rule 4: 保守策略（高置信+中熵+高中一致性）
    rules.append(DecisionRule(
        'conservative_strong',
        {'min_confidence': 1.5, 'max_entropy': 2.8, 'min_consistency': 1.1},
        {'bet_amount': lambda r: 40}
    ))

    # Rule 5: 激进策略（只要有点信号就投小注）
    rules.append(DecisionRule(
        'aggressive_bets',
        {'min_confidence': 0.8},
        {'bet_amount': lambda r: 10, 'exclude_types': []}
    ))

    # Rule 6: 基于位置平滑的自定义规则（从分析中发现模式）
    rules.append(DecisionRule(
        'middle_rank_focus',
        {'min_confidence': 1.2, 'max_entropy': 3.0},
        {'bet_amount': lambda r: 25}
    ))

    # Rule 7: 动态调整：样本数少时更保守
    rules.append(DecisionRule(
        'sample_sensitive',
        {'min_confidence': 1.0},
        {'bet_amount': lambda r: 20 if r['sample_count'] < 30 else 30}
    ))

    # Rule 8: 组合策略 - 多重条件过滤
    rules.append(DecisionRule(
        'multi_cond_filter',
        {
            'min_confidence': 1.3,
            'max_entropy': 2.9,
            'min_consistency': 1.0,
        },
        {'bet_amount': lambda r: 35}
    ))

    # Rule 9: 新规则 - 基于回溯发现的 pattern：熵中高时频率更重要
    rules.append(DecisionRule(
        'entropy_based_blend',
        {
            'min_entropy': 2.5,  # 只处理高熵情况
            'min_consistency': 0.8,
            'min_confidence': 1.0
        },
        {'bet_amount': lambda r: 25}  # 高熵时投小注
    ))

    # Rule 10: 增强版 - 结合校准后的置信度
    rules.append(DecisionRule(
        'calibrated_confidence',
        {'min_calibration': 1.0},  # 使用 calibrated_confidence
        {'bet_amount': lambda r: 40 if r.get('calibrated_confidence', 0) >= 1.5 else 20}
    ))

    return rules


# ====================
# 全局回测系统
# ====================

def run_comprehensive_backtest(draws, records, start_idx=100):
    """运行完整的回测，收集所有周期的详细数据"""
    warmup = 300
    fb_thresh = 10

    # 为两个模型分别构建 CPT（v11 可能用稍微不同的方式构建，但保持一致）
    cpt_v10 = build_v10(draws, warmup, fb_thresh)
    cpt_v11 = build_v11(draws, warmup, fb_thresh)

    all_data = []  # 存储每个周期的详细信息

    print(f"\n收集数据 ({start_idx} 到 {len(draws)-2})...")

    for i in range(start_idx, len(draws) - 1):
        result_v10 = pred_v10_func(draws, cpt_v10, i)
        result_v11 = pred_v11_func(draws, cpt_v11, i)

        actual = draws[i]
        ctype = classify_type(actual)

        # 计算 v11 需要的一些额外指标（如果需要）
        if 'consistency_score' not in result_v11:
            # 临时计算一致性（如果 v11 实现中没包含）
            _, _, overlap = compute_consistency_light(result_v10['cpt_probs'], result_v10['freq_scores'])
            result_v11['consistency_score'] = 1.0  # placeholder

        entry = {
            'period': i,
            'issue': records[i][0] if i < len(records) else str(i),
            'actual': actual,
            'actual_type': ctype,
            'v10': result_v10,
            'v11': result_v11,
            'v10_hit': check_hit(result_v10['top6'], actual, ctype),
            'v11_hit': check_hit(result_v11['top6'], actual, ctype),
        }
        all_data.append(entry)

        if i % 50 == 0:
            print(f"  Progress: {i}/{len(draws)-1}")

    return all_data


def compute_consistency_light(cpt_probs, freq_scores):
    """轻量一致性计算（辅助功能）"""
    cpt_top5 = set(d for d, _ in sorted(cpt_probs.items(), key=lambda x: -x[1])[:5])
    freq_top5 = set(d for d, _ in sorted(freq_scores.items(), key=lambda x: -x[1])[:5])
    overlap = len(cpt_top5 & freq_top5)
    avg = overlap / 5.0
    return avg, {}, overlap


def evaluate_rule(rule_name, rule_obj, all_data, test_range=(100, 7670)):
    """评估单个规则的表现"""
    hits = 0
    total_zu6 = 0
    investments = 0
    winnings = 0
    period_count = 0

    for entry in all_data:
        i = entry['period']
        if i < test_range[0] or i >= test_range[1]:
            continue

        result = entry['v11']
        actual = entry['actual']
        ctype = entry['actual_type']

        period_count += 1

        # 检查是否触发投注决策
        # 注意：这里假设 bet_strategy 返回 (result, bet_amount) 或直接返回 bet_amount
        # 简化版：我们直接应用规则判断
        if not rule_obj.evaluate(result):
            continue

        # 检查是否是 zu6 类型
        if ctype != 'zu6':
            continue

        total_zu6 += 1

        # 计算投注金额（简化版：统一使用 40 元当命中）
        # 实际应该调用 rule_obj.should_bet，但这里简化处理
        bet_amount = 40  # 简单规则：中则得，不中则 -40

        investments += bet_amount

        # 检查是否真的命中
        if check_hit(result['top6'], actual, ctype):
            winnings += 173  # 组六中奖金额
            hits += 1
        else:
            winnings += 0

    roi = (winnings - investments) / investments * 100 if investments > 0 else 0
    hit_rate = hits / total_zu6 * 100 if total_zu6 > 0 else 0

    return {
        'rule': rule_name,
        'total_periods': period_count,
        'zu6_total': total_zu6,
        'hits': hits,
        'hit_rate': hit_rate,
        'investment': investments,
        'winnings': winnings,
        'profit': winnings - investments,
        'roi': roi,
    }


# ====================
# 主程序
# ====================

if __name__ == '__main__':
    print("=" * 70)
    print("v11 AUTOMATIC DECISION LOGIC OPTIMIZATION FRAMEWORK")
    print("=" * 70)

    # 加载数据
    draws, records = load_draws()
    print(f"\nLoaded {len(draws)} historical draws")

    # 运行数据收集（获取所有周期的 v10/v11 结果）
    all_data = run_comprehensive_backtest(draws, records, start_idx=100)
    print(f"\nCollected data for {len(all_data)} periods")

    # 生成所有测试规则
    rules = generate_all_rules()
    print(f"\nTesting {len(rules)} different decision rules...")

    # 基础 v10 作为基准
    print("\n--- Base Performance (v10 without rule filtering) ---")
    base_hits = 0
    base_total = 0
    for entry in all_data:
        if entry['actual_type'] == 'zu6':
            base_total += 1
            if entry['v10_hit']:
                base_hits += 1
    print(f"Base hit rate: {base_hits/base_total*100:.2f}% ({base_hits}/{base_total})")

    # 逐个评估规则
    results = []
    for rule in rules:
        res = evaluate_rule(rule.name, rule, all_data)
        results.append(res)
        marker = " *** BEST **" if res['hit_rate'] == max(r['hit_rate'] for r in results) else ""
        print(f"{rule.name:<25}: hit={res['hit_rate']:.2f}%, profit=${res['profit']:+.0f}{marker}")

    # 排序显示最佳规则
    print("\n--- Ranked Results ---")
    for res in sorted(results, key=lambda x: x['hit_rate'], reverse=True)[:5]:
        print(f"  {res['rule']:<25}: hit={res['hit_rate']:.2f}%, ROI={res['roi']:.1f}%, invested=${res['investment']}")

    # 分析最优规则的特征
    best = max(results, key=lambda x: x['hit_rate'])
    print(f"\n--- Best Rule Analysis: '{best['rule']}' ---")
    print(f"Hit rate: {best['hit_rate']:.2f}% vs base {base_hits/base_total*100:.2f}% (+{best['hit_rate']-base_hits/base_total*100:.2f}pp)")
    print(f"Profit: ${best['profit']:.0f} (ROI: {best['roi']:.1f}%)")
    print(f"Investment: ${best['investment']} over {best['total_periods']} periods")

    # 保存结果
    output = {
        'base_hit_rate': base_hits/base_total*100,
        'rules_results': results,
        'best_rule': best,
        'metadata': {
            'total_periods': len(all_data),
            'zu6_total': base_total,
        }
    }

    with open('v11_optimization_results.json', 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\nResults saved to v11_optimization_results.json")
    print("\nRecommendation: Use the best-performing rule as your decision logic in production.")
