# -*- coding: utf-8 -*-
"""
v11 backward analysis - focused on finding patterns in successful predictions
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'pl3'))

from collections import Counter, defaultdict
import math
import json
from predictor_v10 import CURRENT_PARAMS, _build_cpt, predict_6nums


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


def run_analysis(draws, num_periods=60, start_idx=None):
    """向后运行预测，收集成功案例数据"""
    if start_idx is None:
        start_idx = len(draws) - 1

    warmup = CURRENT_PARAMS['warmup']
    fb_thresh = CURRENT_PARAMS['fallback_threshold']

    # 构建CPT（使用完整历史数据）
    cpt_data = _build_cpt(draws, warmup, fb_thresh)

    results = []
    successful_cases = []

    print(f"Analyzing {num_periods} periods from period {start_idx}\n")

    # 从指定位置向前回溯分析
    for i in range(max(warmup, start_idx - num_periods + 1), min(start_idx + 1, len(draws) - 1)):
        result = predict_6nums(draws, cpt_data, i)
        actual = draws[i]
        ctype = classify_type(actual)

        # Check all 3 digits in top-6
        pred_set = result['top6']
        actual_set = set(actual)
        matched_count = len(actual_set & pred_set)

        # Determine if it's a full hit (组六需要3个数字全在，组三只要两个不同数字)
        all_matched = False
        if ctype == 'zu6':
            all_matched = actual_set.issubset(pred_set)
        elif ctype == 'zu3':
            # Check if both unique digits are in top-6
            unique_digits = set(actual)
            all_matched = unique_digits.issubset(pred_set)
        elif ctype == 'baozi':
            all_matched = actual[0] in pred_set

        case_info = {
            'period': i,
            'issue': records[i][0] if i < len(records) else str(i),
            'actual_number': ''.join(map(str, actual)),
            'actual_type': ctype,
            'predicted_nums': result['nums'],
            'top6': list(result['top6']),
            'confidence': result['confidence'],
            'sample_count': result['sample_count'],
            'entropy': result['entropy'],
            'blend_weight': result['blend_weight'],
            'matched_count': matched_count,
            'all_matched': all_matched,
            'cpt_probs': dict(result['cpt_probs']),
            'freq_scores': dict(result['freq_scores']),
            'fused_scores': dict(result['scores']),
            'ranked': [(str(d), round(v, 4)) for d, v in result['ranked']],
        }

        results.append(case_info)

        if all_matched:
            successful_cases.append(case_info)
            print(f"SUCCESS: Issue {case_info['issue']} ({ctype}), Actual: {actual}, Pred: {result['nums']}")
            print(f"  Conf={result['confidence']:.4f}, Sample={result['sample_count']}, Entropy={result['entropy']:.3f}, BlendW={result['blend_weight']:.3f}")

    # Summary statistics for successes
    if successful_cases:
        print(f"\n{'='*60}")
        print(f"SUCCESS SUMMARY ({len(successful_cases)} cases)")
        print(f"{'='*60}")

        confs = [c['confidence'] for c in successful_cases]
        samples = [c['sample_count'] for c in successful_cases]
        entropies = [c['entropy'] for c in successful_cases]
        blends = [c['blend_weight'] for c in successful_cases]

        print(f"\nConfidence:   min={min(confs):.3f}, max={max(confs):.3f}, avg={sum(confs)/len(confs):.3f}")
        print(f"Sample count: min={min(samples)}, max={max(samples)}, avg={sum(samples)/len(samples):.1f}")
        print(f"Entropy:      min={min(entropies):.3f}, max={max(entropies):.3f}, avg={sum(entropies)/len(entropies):.3f}")
        print(f"Blend weight: min={min(blends):.3f}, max={max(blends):.3f}, avg={sum(blends)/len(blends):.3f}")

        # Digit frequency in successful cases
        digit_freq = Counter()
        for case in successful_cases:
            actual_num = case['actual_number']
            for d in actual_num:
                digit_freq[int(d)] += 1

        print(f"\nDigit frequency in successful cases:")
        for d in range(10):
            print(f"  {d}: {digit_freq[d]} times ({digit_freq[d]/len(successful_cases)*100:.1f}%)")

        # Analysis of position ranking
        rank_positions = {0: [], 1: [], 2: [], 3: [], 4: [], 5: []}
        for case in successful_cases:
            actual_num = case['actual_number']
            ranked = case['ranked']
            for d in actual_num:
                for pos, (digit_str, _) in enumerate(ranked):
                    if int(d) == int(digit_str):
                        rank_positions[pos].append(d)
                        break

        print(f"\nPosition distribution of correct digits in predicted top-6:")
        for pos in range(6):
            count = len(rank_positions[pos])
            if count > 0:
                print(f"  Position {pos+1}: {count} occurrences")

    return results, successful_cases


if __name__ == '__main__':
    filepath = 'pl3开奖历史.txt'

    print("Loading data...")
    draws, records = parse_file(filepath)
    print(f"Total valid draws: {len(draws)}")

    # Analyze last 60 periods
    num_periods = 60
    start_idx = len(draws) - 1

    results, successes = run_analysis(draws, num_periods, start_idx)

    # Save data to JSON for further analysis
    output_data = {
        'total_draws': len(draws),
        'analyzed_periods': num_periods,
        'num_successes': len(successes),
        'success_rate': len(successes) / len(results) * 100 if results else 0,
        'cases': results,
        'successes': successes,
    }

    with open('backward_analysis_v11.json', 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"\nResults saved to backward_analysis_v11.json")
    print(f"Analyzed {len(results)} periods, found {len(successes)} successful predictions")
