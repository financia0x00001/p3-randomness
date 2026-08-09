#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v11 多模型共识投票系统 - 增强版

融合多个独立预测模型（v7, v8, v9, v10, v11）的预测结果，
通过共识投票和置信度加权生成最终预测。
"""

import sys
sys.path.insert(0, 'pl3')
from collections import Counter, defaultdict
import json

# Import multiple models
try:
    from predictor_v7 import predict_6nums as pred_v7_func
    from predictor_v8 import predict_6nums as pred_v8_func
    from predictor_v9 import predict_6nums as pred_v9_func
    from predictor_v10 import predict_6nums as pred_v10_func, _build_cpt as build_v10_cpt
    from predictor_v11 import predict_6nums as pred_v11_func
except Exception as e:
    print(f"Import models failed: {e}")
    raise


def load_draws(filepath='pl3开奖历史.txt'):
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
        except:
            pass
    return draws, records


def classify_type(digits):
    c = Counter(digits)
    counts = sorted(c.values(), reverse=True)
    if counts[0] == 3: return 'baozi'
    elif counts[0] == 2: return 'zu3'
    else: return 'zu6'


def check_hit(pred_set, actual, ctype):
    if ctype != 'zu6':
        return False
    return set(actual).issubset(pred_set)


class MultiModelConsensus:
    def __init__(self, weights=None):
        self.models = {
            'v7': pred_v7_func,
            'v8': pred_v8_func,
            'v9': pred_v9_func,
            'v10': pred_v10_func,
            'v11': pred_v11_func,
        }
        if weights is None:
            self.weights = {k: 1.0 / len(self.models) for k in self.models}
        else:
            total = sum(weights.get(m, 0) for m in self.models)
            self.weights = {m: weights.get(m, 0) / total for m in self.models}
        self.consecutive_misses = 0

    def _process_result(self, result):
        nums = result.get('nums', [])
        if nums and isinstance(nums[0], str):
            nums = [int(n) for n in nums]
        score_dict = result.get('scores', {})
        if score_dict:
            first = list(score_dict.keys())[0]
            if isinstance(first, str):
                score_dict = {int(k): v for k, v in score_dict.items()}
        return {
            'nums': nums[:6],
            'scores': score_dict,
            'confidence': float(result.get('confidence', 0)),
            'entropy': float(result.get('entropy', 0)),
            'sample_count': int(result.get('sample_count', 0)),
            'top6': set(nums[:6]),
        }

    def get_prediction(self, draws, i, cpt_data):
        """收集所有模型的预测，构建共识结果"""
        model_results = {}
        all_top6_sets = []
        confidences = []
        entropies = []
        sample_counts = []

        for name, func in self.models.items():
            if name in ['v9', 'v10', 'v11']:
                result = func(draws, cpt_data, i)
            else:
                result = func(draws, i)

            processed = self._process_result(result)
            model_results[name] = processed
            all_top6_sets.append(processed['top6'])
            confidences.append(processed['confidence'])
            entropies.append(processed['entropy'])
            sample_counts.append(processed['sample_count'])

        # 共识决策：统计每个数字在所有模型中的出现次数（权重模型计数）
        vote_weight = Counter()
        for name, res in model_results.items():
            for num in res['nums'][:6]:
                vote_weight[num] += self.weights[name]

        # 按加权票数排序
        ranked_votes = sorted(vote_weight.items(), key=lambda x: (-x[1], -x[0]))
        consensus_nums = [d for d, _ in ranked_votes[:6]]

        # 计算共识度：使用集合交集衡量模型间一致性
        if all_top6_sets:
            common = set.intersection(*all_top6_sets)
            consensus_degree = len(common) / 6.0  # 平均交集大小
        else:
            consensus_degree = 0.0

        # 融合分数：对每个数字计算各模型分数的加权平均
        fused_scores = defaultdict(float)
        for name, res in model_results.items():
            for d in range(10):
                fused_scores[d] += res['scores'].get(d, 0.1) * self.weights[name]

        # 根据共识度调整：低共识时更多依赖投票数，高共识时更多依赖模型分数
        adjusted_scores = {}
        for d in range(10):
            base_score = fused_scores[d]
            vote_score = vote_weight[d] / sum(self.weights.values())
            weight = 0.5 + 0.5 * consensus_degree  # 共识越高越信任模型分数
            adjusted_scores[d] = base_score * weight + vote_score * (1 - weight)

        ranked_fused = sorted(adjusted_scores.items(), key=lambda x: (-x[1], -x[0]))
        final_nums = [d for d, _ in ranked_fused[:6]]

        # 校准后的置信度和熵
        avg_conf = sum(confidences) / len(confidences)
        # 共识度高则提升置信度，共识度低则降低
        calibrated_conf = avg_conf * (0.7 + 0.3 * consensus_degree)
        adj_entropy = sum(entropies) / len(entropies) * (1 + 0.2 * (1 - consensus_degree))

        return {
            'nums': final_nums,
            'scores': adjusted_scores,
            'ranked': [(str(d), round(v, 4)) for d, v in ranked_fused],
            'confidence': calibrated_conf,
            'calibrated_confidence': calibrated_conf,
            'entropy': adj_entropy,
            'sample_count': int(sum(sample_counts) / len(sample_counts)),
            'top6': set(final_nums),
            'consensus_degree': consensus_degree,  # 新增指标：模型间一致性
            'vote_weights': dict(vote_weight),
            'model_confidences': dict(zip(model_results.keys(), confidences)),
        }

    def should_bet(self, result, actual, ctype):
        """基于多指标决定是否投注"""
        if ctype != 'zu6':
            return 0, 'not_zu6'

        cs = result['consensus_degree']
        conf = result['confidence']
        ent = result['entropy']

        # 更宽松的决策条件：只要有基本信号就考虑投注
        if conf < 0.8:
            return 0, 'low_confidence'

        if ent > 3.5:
            return 0, 'high_entropy'

        # 连续未命中惩罚
        if self.consecutive_misses >= 3:
            amount = int(20 * (1 - self.consecutive_misses * 0.15))
            if amount <= 5:
                return 0, 'too_many_consecutive_misses'
            return amount, f"penalty_{self.consecutive_misses}"

        # 动态投注金额：根据置信度和共识度调整
        base_amount = 40
        multiplier = 1.0
        if conf >= 1.5:
            multiplier += 0.3  # 高置信度加30%
        if cs > 0.3:
            multiplier += cs * 0.5  # 共识度越高越加大赌注

        amount = int(base_amount * multiplier)
        amount = max(20, min(100, amount))

        return amount, f"cs={cs:.2f},conf={conf:.2f},ent={ent:.2f}"

    def update_state(self, was_bet, was_hit):
        if not was_bet:
            self.consecutive_misses += 1
        else:
            if not was_hit:
                self.consecutive_misses += 1
            else:
                self.consecutive_misses = 0


def run_backtest_with_engine(draws, records, engine, start_idx, end_idx, cpt_data):
    warmup = 300
    stats = {'total_periods': 0, 'zu6_total': 0, 'bets_placed': 0, 'hits': 0,
             'investment': 0, 'winnings': 0, 'bet_details': []}

    print(f"Backtesting from period {start_idx} to {end_idx}...")

    bet_count = 0
    for i in range(max(warmup, start_idx), min(end_idx, len(draws) - 1)):
        result = engine.get_prediction(draws, i, cpt_data)
        actual = draws[i]
        ctype = classify_type(actual)

        stats['total_periods'] += 1
        if ctype == 'zu6':
            stats['zu6_total'] += 1

        amount, reason = engine.should_bet(result, actual, ctype)

        if amount > 0:
            hit = check_hit(result['top6'], actual, ctype)
            stats['bets_placed'] += 1
            stats['investment'] += amount
            if hit:
                stats['hits'] += 1
                stats['winnings'] += amount * (173/40)
                engine.update_state(was_bet=True, was_hit=True)
            else:
                engine.update_state(was_bet=True, was_hit=False)

            stats['bet_details'].append({
                'period': i, 'issue': records[i][0] if i < len(records) else str(i),
                'actual': ''.join(map(str, actual)), 'prediction': result['nums'],
                'amount': amount, 'hit': hit, 'reason': reason,
                'cs': result['consensus_degree'], 'conf': result['confidence'], 'ent': result['entropy']
            })
            bet_count += 1

        if i % 500 == 0 or bet_count > 0:
            print(f"  Period {i}, Bets so far: {stats['bets_placed']}")

    roi = (stats['winnings'] - stats['investment']) / stats['investment'] * 100 if stats['investment'] > 0 else 0
    hit_rate = stats['hits'] / stats['bets_placed'] * 100 if stats['bets_placed'] > 0 else 0
    zu6_hit_rate = stats['hits'] / stats['zu6_total'] * 100 if stats['zu6_total'] > 0 else 0

    stats.update({'roi': roi, 'hit_rate': hit_rate, 'zu6_hit_rate': zu6_hit_rate,
                  'profit': stats['winnings'] - stats['investment']})
    return stats


def main():
    print("=" * 70)
    print("MULTI-MODEL CONSENSUS BACKTESTING FRAMEWORK")
    print("=" * 70)

    draws, records = load_draws()
    print(f"Loaded {len(draws)} historical draws")

    # ====================
    # 基准测试：v10单模型
    # ====================
    print("\n--- BASELINE TEST: v10 Single Model ---")
    warmup = 300
    cpt_built = build_v10_cpt(draws, warmup, 10) if len(draws) > warmup + 10 else None

    stats_v10 = {'total_periods': 0, 'zu6_total': 0, 'bets_placed': 0, 'hits': 0,
                 'investment': 0, 'winnings': 0, 'bet_details': []}

    print("Running v10 backtest (periods 300-2000)...")
    for i in range(warmup, min(2000, len(draws)-1)):
        if cpt_built is not None:
            result = pred_v10_func(draws, cpt_built, i)
        else:
            result = pred_v10_func(draws, i)
        actual = draws[i]
        ctype = classify_type(actual)

        stats_v10['total_periods'] += 1
        if ctype == 'zu6':
            stats_v10['zu6_total'] += 1

        if result['confidence'] > 1.2 and ctype == 'zu6':
            hit = check_hit(result['top6'], actual, ctype)
            stats_v10['bets_placed'] += 1
            stats_v10['investment'] += 40
            if hit:
                stats_v10['hits'] += 1
                stats_v10['winnings'] += 40 * (173/40)

    v10_roi = (stats_v10['winnings'] - stats_v10['investment']) / stats_v10['investment'] * 100 if stats_v10['investment'] > 0 else 0
    v10_hit = stats_v10['hits'] / stats_v10['bets_placed'] * 100 if stats_v10['bets_placed'] > 0 else 0
    print(f"v10 ROI: {v10_roi:.1f}%, Hit Rate: {v10_hit:.2f}%, Bets: {stats_v10['bets_placed']}")

    # ====================
    # 多模型共识测试
    # ====================
    print("\n--- MULTI-MODEL CONSENSUS TEST ---")
    engine = MultiModelConsensus(weights=None)

    stats_multi = run_backtest_with_engine(draws, records, engine,
                                           start_idx=300, end_idx=2000,
                                           cpt_data=cpt_built)

    print(f"\nMulti-model consensus ROI: {stats_multi['roi']:.1f}%")
    print(f"Hit Rate: {stats_multi['hit_rate']:.2f}% ({stats_multi['hits']}/{stats_multi['bets_placed']})")
    print(f"Zu6 Hit Rate: {stats_multi['zu6_hit_rate']:.2f}%")
    print(f"Bets Placed: {stats_multi['bets_placed']}")
    print(f"Total Investment: ${stats_multi['investment']}")
    print(f"Final Profit: ${stats_multi['profit']:.2f}")

    # ====================
    # 比较分析
    # ====================
    print("\n" + "=" * 70)
    print("COMPARISON SUMMARY")
    print("=" * 70)
    zu6_rate_v10 = stats_v10['hits'] / stats_v10['zu6_total'] * 100 if stats_v10['zu6_total'] > 0 else 0
    print(f"{'Model':<25} {'ROI':>10} {'HitRate':>10} {'Bets':>8} {'Zu6%':>8}")
    print("-" * 65)
    print(f"{'v10 (baseline)':<25} {v10_roi:>10.1f} {v10_hit:>10.2f} {stats_v10['bets_placed']:>8} {zu6_rate_v10:>7.2f}%")
    print(f"{'Multi-Model Consensus':<25} {stats_multi['roi']:>10.1f} {stats_multi['hit_rate']:>10.2f} {stats_multi['bets_placed']:>8} {stats_multi['zu6_hit_rate']:>7.2f}%")

    improvement = stats_multi['roi'] - v10_roi
    print(f"\nImprovement in ROI: {improvement:.1f} percentage points")

    if stats_multi['bets_placed'] == 0:
        print("\nNote: Multi-model placed no bets during the test period.")
        use_for_claude = False
    elif improvement > 5:
        use_for_claude = True
        print("Significant improvement detected!")
    elif improvement > 0:
        use_for_claude = False
        print("Small improvement, may need further validation")
    else:
        use_for_claude = False
        print("Multi-model consensus underperforms single model")

    # Save results
    output = {
        'v10_baseline': {'roi': v10_roi, 'hit_rate': v10_hit, 'bets': stats_v10['bets_placed'],
                         'hits': stats_v10['hits'], 'investment': stats_v10['investment']},
        'multi_model': {'roi': stats_multi['roi'], 'hit_rate': stats_multi['hit_rate'],
                        'bets': stats_multi['bets_placed'], 'hits': stats_multi['hits'],
                        'zu6_hit_rate': stats_multi['zu6_hit_rate']},
        'comparison': {'improvement': improvement, 'recommended': use_for_claude},
        'metadata': {'total_draws': len(draws)},
    }

    with open('multi_model_consensus_result.json', 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to multi_model_consensus_result.json")
    return use_for_claude


if __name__ == '__main__':
    try:
        result = main()
        sys.exit(0)
    except Exception as e:
        print("Error:", str(e))
        import traceback
        traceback.print_exc()
        sys.exit(1)
