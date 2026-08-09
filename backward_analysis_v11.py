# -*- coding: utf-8 -*-
"""
v11 backward analysis - look for patterns in successful predictions
Run predictions backwards from current data, identify when we got lucky
and analyze what characteristics those cases had
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'pl3'))

from collections import Counter, defaultdict
import math
from predictor_v10 import CURRENT_PARAMS, _bs_pat, _build_cpt, predict_6nums, _compute_freq_scores
from predictor_v7 import _extract_digits as _extract_digits_v7


def parse_file(filepath):
    """从文件解析所有开奖记录"""
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    draws = []
    records = []
    seen_issues = set()

    for line in lines:
        if not line.strip():
            continue
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            issue = parts[0]
            d0, d1, d2 = int(parts[2]), int(parts[3]), int(parts[4])
            if issue not in seen_issues:
                seen_issues.add(issue)
                draws.append([d0, d1, d2])
                records.append((issue, [d0, d1, d2]))
        except (ValueError, IndexError):
            continue

    return draws, records


def classify_type(digits):
    c = Counter(digits)
    counts = sorted(c.values(), reverse=True)
    if counts[0] == 3:
        return 'baozi'
    elif counts[0] == 2:
        return 'zu3'
    else:
        return 'zu6'


def compute_match_metrics(actual, pred_result):
    """计算预测与实际的匹配程度"""
    actual_set = set(actual)
    pred_set = pred_result['top6']
    matched_count = len(actual_set & pred_set)

    # 检查是否全中（组六：3个数字都在pred里；组三：2个不同数字都在pred里）
    ctype = classify_type(actual)
    all_matched = False
    if ctype == 'zu6':
        all_matched = actual_set.issubset(pred_set)
    elif ctype == 'zu3':
        all_matched = True  # 组三只要两个不同数字在预测中就算中奖
    else:  # baozi
        all_matched = actual[0] in pred_set

    return {
        'matched_count': matched_count,
        'all_matched': all_matched,
        'ctype': ctype,
        'actual': actual,
    }


def analyze_backward_predictions(draws, num_periods=60, start_idx=None):
    """向后运行预测，分析成功时的特征"""
    if start_idx is None:
        start_idx = len(draws) - 1

    warmup = CURRENT_PARAMS['warmup']
    fb_thresh = CURRENT_PARAMS['fallback_threshold']

    # 构建CPT（使用完整历史数据）
    cpt_data = _build_cpt(draws, warmup, fb_thresh)

    results = []
    successful_cases = []  # 记录所有预测成功的案例

    print("\n" + "="*80)
    print("Backward Analysis for v11")
    print(f"Analyzing {num_periods} periods from period {start_idx}")
    print("="*80 + "\n")

    # 从指定位置向前回溯分析
    for i in range(max(warmup, start_idx - num_periods + 1), start_idx + 1):
        if i >= len(draws) - 1:
            continue

        # 获取预测
        result = predict_6nums(draws, cpt_data, i)

        # 获取实际结果（i期是要预测的期）
        actual = draws[i]
        ctype = classify_type(actual)

        # 计算匹配指标
        metrics = compute_match_metrics(actual, result)

        case_info = {
            'period': i,
            'issue': records[i][0] if i < len(records) else f'{draws[i]}',
            'actual_number': ''.join(map(str, actual)),
            'actual_type': ctype,
            'predicted_6': ''.join(map(str, result['nums'])),
            'top6_set': result['top6'],
            'confidence': result['confidence'],
            'sample_count': result['sample_count'],
            'entropy': result['entropy'],
            'blend_weight': result['blend_weight'],
            'matched_count': metrics['matched_count'],
            'all_matched': metrics['all_matched'],
            'cpt_probs': result['cpt_probs'].copy(),
            'freq_scores': result['freq_scores'].copy(),
            'fused_scores': result['scores'].copy(),
        }

        results.append(case_info)

        # 如果全部命中，记录详细特征
        if metrics['all_matched']:
            successful_cases.append(case_info)
            print(f"*** SUCCESS: Period {i}, Issue {case_info['issue']} ({ctype}), Matched {metrics['matched_count']}/3 ***")
            print(f"  Predict: {result['nums']}, Actual: {actual}")
            print(f"  Confidence: {result['confidence']:.4f}, Sample: {result['sample_count']}, Entropy: {result['entropy']:.4f}")
            print(f"  Blend W: {result['blend_weight']:.3f}")

        # 打印每期的简要信息（可选，按需要启用）
        if i % max(1, num_periods // 10) == 0 or i == start_idx - num_periods + 1:
            status = "S" if metrics['all_matched'] else ("M" if metrics['matched_count'] > 0 else "")
            print(f"P{i:4d} (Issue {case_info['issue'][:4]}): pred={result['nums'][:3]}.. | match={metrics['matched_count']}/3 | conf={result['confidence']:.2f} [S]" if metrics['all_matched'] else f"P{i:4d} (Issue {case_info['issue'][:4]}): pred={result['nums'][:3]}.. | match={metrics['matched_count']}/3 | conf={result['confidence']:.2f}")

    # 分析成功案例的特征
    if successful_cases:
        print(f"\n{'='*80}")
        print(f"成功案例分析 ({len(successful_cases)} 个案例)")
        print(f"{'='*80}")

        # 特征统计
        conf_range = [c['confidence'] for c in successful_cases]
        sample_range = [c['sample_count'] for c in successful_cases]
        entropy_range = [c['entropy'] for c in successful_cases]
        blend_range = [c['blend_weight'] for c in successful_cases]

        print(f"\n置信度分布: min={min(conf_range):.3f}, max={max(conf_range):.3f}, avg={sum(conf_range)/len(conf_range):.3f}")
        print(f"CPT样本数: min={min(sample_range)}, max={max(sample_range)}, avg={sum(sample_range)/len(sample_range):.1f}")
        print(f"CPT熵: min={min(entropy_range):.3f}, max={max(entropy_range):.3f}, avg={sum(entropy_range)/len(entropy_range):.3f}")
        print(f"融合权重: min={min(blend_range):.3f}, max={max(blend_range):.3f}, avg={sum(blend_range)/len(blend_range):.3f}")

        # 查看前几位数字的特征
        print("\n--- 成功案例中各数字的出现频率 ---")
        digit_freq = Counter()
        for case in successful_cases:
            actual_key = case.get('actual') or case.get('actual_number', '')
            if actual_key:
                for d in str(actual_key):
                    digit_freq[int(d)] += 1

        for d in range(10):
            count = digit_freq[d]
            print(f"  数字{d}: {count}次出现 ({count/len(successful_cases)*100:.1f}%)")

        # 分析成功案例的预测排名特征
        print("\n--- 成功案例中，正确数字在预测中的排名 ---")
        rank_stats = {i: [] for i in range(6)}
        for case in successful_cases:
            actual_key = case.get('actual') or case.get('actual_number', '')
            if isinstance(actual_key, list):
                actual_digits = actual_key
            elif isinstance(actual_key, str) and len(actual_key) == 3:
                actual_digits = [int(d) for d in actual_key]
            else:
                continue

            ranked = case['ranked']  # [(digit, score), ...]
            # 找到每个正确数字在排名中的位置
            for d in actual_digits:
                for pos, (digit, _) in enumerate(ranked):
                    if d == digit:
                        rank_stats[pos].append(d)
                        break

        for pos in range(6):
            if rank_stats[pos]:
                print(f"  排名{pos+1}: {len(rank_stats[pos])}个正确数字来自实际开奖")

        # 分析成功案例的熵值分布
        print("\n--- 成功案例的熵值分布 ---")
        low_entropy = sum(1 for e in entropy_range if e < 1.0)
        mid_entropy = sum(1 for e in entropy_range if 1.0 <= e < 2.0)
        high_entropy = sum(1 for e in entropy_range if e >= 2.0)
        print(f"  低熵(<1.0): {low_entropy} 例")
        print(f"  中熵(1.0-2.0): {mid_entropy} 例")
        print(f"  高熵(>=2.0): {high_entropy} 例")

        # 分析融合权重的相关性
        print("\n--- 融合权重与是否全中的关系 ---")
        low_blend = sum(1 for b in blend_range if b < 0.3)
        high_blend = sum(1 for b in blend_range if b >= 0.3)
        print(f"  融合低权重(<0.3): {low_blend} 例")
        print(f"  融合高权重(>=0.3): {high_blend} 例")

        # 寻找模式：哪些情况下容易全中
        print(f"\n--- 潜在模式探索 ---")
        for case in successful_cases[:5]:  # 展示前5个成功案例
            print(f"\n案例 {case['issue']}:")
            actual_key = case.get('actual') or case.get('actual_number', '')
            if isinstance(actual_key, list):
                actual_digits = actual_key
            elif isinstance(actual_key, str) and len(actual_key) == 3:
                actual_digits = [int(d) for d in actual_key]
            else:
                actual_digits = case.get('actual', [])
            print(f"  Actual: {actual_digits} ({case['actual_type']})")
            print(f"  Predict Top3: {case['nums'][:3]}")
            print(f"  CPT Prob: {dict(sorted(case['cpt_probs'].items(), key=lambda x: (-x[1], x[0])))}")
            print(f"  Freq Score: {dict(sorted(case['freq_scores'].items(), key=lambda x: (-x[1], x[0])))}")

    return results, successful_cases


def find_patterns_in_successes(successful_cases, draws):
    """Deeply explore patterns in successful cases"""
    if not successful_cases:
        print("\n没有成功案例需要分析")
        return

    print("\n" + "="*80)
    print("v11 Pattern Exploration")
    print("="*80)

    # 模式1：成功的案例中，预测前几位与实际的对应关系
    print("\n1. 预测前几位匹配分析:")
    for case in successful_cases[:10]:
        actual = case['actual']
        pred = case['nums']
        matches_pos = [d for i, d in enumerate(actual) if d in pred[:3]]
        print(f"  {case['issue'][:4]}: pred_top3={pred[:3]}, actual_matches={matches_pos}")

    # 模式2：CPT熵和成功的关系
    print("\n2. CPT熵与命中:")
    for case in successful_cases[:10]:
        print(f"  {case['issue'][:4]}: entropy={case['entropy']:.3f}, conf={case['confidence']:.3f}, sample={case['sample_count']}")

    # 模式3：融合权重与成功的关系
    print("\n3. 融合权重分析:")
    low_w = [c for c in successful_cases if c['blend_weight'] < 0.3]
    high_w = [c for c in successful_cases if c['blend_weight'] >= 0.3]
    print(f"  低权重成功: {len(low_w)} 例, avg_entropy={sum(c['entropy'] for c in low_w)/len(low_w):.3f}")
    print(f"  高权重成功: {len(high_w)} 例, avg_entropy={sum(c['entropy'] for c in high_w)/len(high_w):.3f}")


def run_backtest_on_range(draws, num_periods=60, start_idx=None):
    """对指定范围内的时期进行回测，记录详细数据"""
    if start_idx is None:
        start_idx = len(draws) - 1

    warmup = CURRENT_PARAMS['warmup']
    fb_thresh = CURRENT_PARAMS['fallback_threshold']
    cpt_data = _build_cpt(draws, warmup, fb_thresh)

    records = []
    seen = set()
    for line in open('pl3开奖历史.txt', 'r', encoding='utf-8'):
        parts = line.strip().split()
        if len(parts) >= 5:
            issue = parts[0]
            if issue not in seen:
                seen.add(issue)
                records.append((issue, [int(parts[2]), int(parts[3]), int(parts[4])]))

    # 构建映射
    issue_to_index = {issue: i for i, (issue, _) in enumerate(records)}

    backtest_results = []

    for i in range(max(warmup, start_idx - num_periods), min(start_idx + 1, len(draws) - 1)):
        if i >= len(draws) - 1:
            continue

        result = predict_6nums(draws, cpt_data, i)
        actual = draws[i]
        issue = records[i][0] if i < len(records) else ''

        metrics = compute_match_metrics(actual, result)

        backtest_results.append({
            'issue': issue,
            'period_idx': i,
            'actual': actual,
            'actual_type': classify_type(actual),
            'predicted_nums': result['nums'],
            'top6_set': result['top6'],
            'confidence': result['confidence'],
            'sample_count': result['sample_count'],
            'entropy': result['entropy'],
            'blend_weight': result['blend_weight'],
            'matched_count': metrics['matched_count'],
            'all_matched': metrics['all_matched'],
        })

    # 统计命中率
    zu6_total = sum(1 for r in backtest_results if r['actual_type'] == 'zu6')
    zu6_hit = sum(1 for r in backtest_results if r['actual_type'] == 'zu6' and r['all_matched'])

    print(f"\n回测总结 (覆盖 {len(backtest_results)} 期):")
    print(f"  总组六期数: {zu6_total}, 组六命中: {zu6_hit}, 命中率: {zu6_hit/zu6_total*100:.1f}%")
    print(f"  全中率 (所有期): {sum(1 for r in backtest_results if r['all_matched'])/len(backtest_results)*100:.1f}%")

    return backtest_results


if __name__ == '__main__':
    filepath = 'pl3开奖历史.txt'

    # 加载数据
    print("加载数据...")
    draws, records = parse_file(filepath)
    print(f"共加载 {len(draws)} 期有效开奖数据")

    # 选择回溯范围（最近60期）
    num_periods = 60
    start_idx = len(draws) - 1  # 从最新一期开始

    # 执行向后分析和回测
    results, successes = analyze_backward_predictions(draws, num_periods, start_idx)
    backtest_results = run_backtest_on_range(draws, num_periods, start_idx)

    # 进一步模式分析
    find_patterns_in_successes(successes, draws)

    # 导出详细数据用于后续分析
    import json
    output_file = 'backward_analysis_v11.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            'backtest_results': backtest_results,
            'successes': successes,
            'total_draws': len(draws),
            'analyzed_periods': num_periods,
        }, f, ensure_ascii=False, indent=2)

    print(f"\n详细数据已导出至 {output_file}")
    print("\n下一步建议：分析这些成功案例，寻找可用于v11的规律")