# -*- coding: utf-8 -*-
"""
v11 pattern discovery - Comparative analysis between success and failure cases
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'pl3'))

from collections import Counter, defaultdict
import math
import json
from predictor_v10 import CURRENT_PARAMS, _build_cpt, predict_6nums


def run_comprehensive_analysis(draws, num_periods=60, start_idx=None):
    """对比分析成功和失败案例的特征差异"""
    if start_idx is None:
        start_idx = len(draws) - 1

    warmup = CURRENT_PARAMS['warmup']
    fb_thresh = CURRENT_PARAMS['fallback_threshold']
    cpt_data = _build_cpt(draws, warmup, fb_thresh)

    results = []
    successes = []
    failures = []

    print("Running comprehensive backward analysis...\n")

    for i in range(max(warmup, start_idx - num_periods + 1), min(start_idx + 1, len(draws) - 1)):
        result = predict_6nums(draws, cpt_data, i)
        actual = draws[i]
        ctype = classify_type(actual)
        pred_set = result['top6']
        actual_set = set(actual)
        matched_count = len(actual_set & pred_set)

        # Get ranked list from result
        ranked_result = result.get('ranked', [])
        if not ranked_result and hasattr(result, 'ranked'):
            ranked_result = result.ranked

        # Determine full hit
        all_matched = False
        if ctype == 'zu6':
            all_matched = actual_set.issubset(pred_set)
        elif ctype == 'zu3':
            unique_digits = set(actual)
            all_matched = unique_digits.issubset(pred_set)
        elif ctype == 'baozi':
            all_matched = actual[0] in pred_set

        case_info = {
            'issue': records[i][0] if i < len(records) else str(i),
            'period': i,
            'actual_number': ''.join(map(str, actual)),
            'actual_type': ctype,
            'predicted_nums': result['nums'],
            'confidence': result['confidence'],
            'sample_count': result['sample_count'],
            'entropy': result['entropy'],
            'blend_weight': result['blend_weight'],
            'matched_count': matched_count,
            'all_matched': all_matched,
            'cpt_probs': result['cpt_probs'],
            'freq_scores': result['freq_scores'],
            'fused_scores': result['scores'],
            'ranked': ranked_result,  # Add ranked info
        }

        results.append(case_info)

        if all_matched:
            successes.append(case_info)
        else:
            failures.append(case_info)

    print(f"Total analyzed: {len(results)}")
    print(f"Successes: {len(successes)}, Failures: {len(failures)}")
    print(f"Success rate: {len(successes)/len(results)*100:.1f}%\n")

    # Calculate per-digit metrics for successes vs failures
    print("=" * 80)
    print("PATTERN ANALYSIS FOR v11")
    print("=" * 80)

    # 1. Analysis by confidence intervals
    print("\n1. CONFIDENCE DISTRIBUTION")
    conf_bins_success = {'low': [], 'medium': [], 'high': []}
    conf_bins_failure = {'low': [], 'medium': [], 'high': []}

    for c in successes:
        level = 'low' if c['confidence'] < 1.5 else ('medium' if c['confidence'] < 2.5 else 'high')
        conf_bins_success[level].append(c)

    for c in failures:
        level = 'low' if c['confidence'] < 1.5 else ('medium' if c['confidence'] < 2.5 else 'high')
        conf_bins_failure[level].append(c)

    for level in ['low', 'medium', 'high']:
        s_count = len(conf_bins_success.get(level, []))
        f_count = len(conf_bins_failure.get(level, []))
        total = s_count + f_count
        if total > 0:
            print(f"  {level}: Success={s_count}, Failure={f_count}, Success rate={s_count/total*100:.1f}%")

    # 2. Analysis by entropy ranges
    print("\n2. ENTROPY DISTRIBUTION (CPT Uniformity)")
    ent_bins_success = {'low': [], 'medium': [], 'high': []}
    ent_bins_failure = {'low': [], 'medium': [], 'high': []}

    for c in successes:
        level = 'low' if c['entropy'] < 2.5 else ('medium' if c['entropy'] < 3.0 else 'high')
        ent_bins_success[level].append(c)

    for c in failures:
        level = 'low' if c['entropy'] < 2.5 else ('medium' if c['entropy'] < 3.0 else 'high')
        ent_bins_failure[level].append(c)

    for level in ['low', 'medium', 'high']:
        s_count = len(ent_bins_success.get(level, []))
        f_count = len(ent_bins_failure.get(level, []))
        total = s_count + f_count
        if total > 0:
            print(f"  {level} entropy ({level}): Success={s_count}, Failure={f_count}, Success rate={s_count/total*100:.1f}%")

    # 3. Sample count analysis
    print("\n3. SAMPLE COUNT DISTRIBUTION")
    sample_bins_success = {'small': [], 'medium': [], 'large': []}
    sample_bins_failure = {'small': [], 'medium': [], 'large': []}

    for c in successes:
        level = 'small' if c['sample_count'] < 15 else ('medium' if c['sample_count'] < 30 else 'large')
        sample_bins_success[level].append(c)

    for c in failures:
        level = 'small' if c['sample_count'] < 15 else ('medium' if c['sample_count'] < 30 else 'large')
        sample_bins_failure[level].append(c)

    for level in ['small', 'medium', 'large']:
        s_count = len(sample_bins_success.get(level, []))
        f_count = len(sample_bins_failure.get(level, []))
        total = s_count + f_count
        if total > 0:
            print(f"  {level} samples: Success={s_count}, Failure={f_count}, Success rate={s_count/total*100:.1f}%")

    # 4. Blend weight analysis
    print("\n4. BLEND WEIGHT DISTRIBUTION")
    blend_bins_success = {'low': [], 'medium': [], 'high': []}
    blend_bins_failure = {'low': [], 'medium': [], 'high': []}

    for c in successes:
        level = 'low' if c['blend_weight'] < 0.30 else ('medium' if c['blend_weight'] < 0.35 else 'high')
        blend_bins_success[level].append(c)

    for c in failures:
        level = 'low' if c['blend_weight'] < 0.30 else ('medium' if c['blend_weight'] < 0.35 else 'high')
        blend_bins_failure[level].append(c)

    for level in ['low', 'medium', 'high']:
        s_count = len(blend_bins_success.get(level, []))
        f_count = len(blend_bins_failure.get(level, []))
        total = s_count + f_count
        if total > 0:
            avg_conf_s = sum(cc['confidence'] for cc in blend_bins_success.get(level, [])) / s_count if s_count else 0
            print(f"  {level} blend (avg_cpt_conf={avg_conf_s:.2f}): Success={s_count}, Failure={f_count}")

    # 5. Key insight: How often do successful predictions put correct digits at specific ranks?
    print("\n5. RANKING ANALYSIS - Where do correct digits appear in the prediction order?")
    rank_success = [0] * 6
    rank_failure = [0] * 6

    for c in successes:
        actual_num = c['actual_number']
        ranked = c.get('ranked', [])
        if not ranked or isinstance(ranked, dict):
            # Convert dict to list of tuples if needed
            if isinstance(ranked, dict):
                ranked = list(ranked.items())
            else:
                continue
        for d in actual_num:
            found = False
            for pos, (digit_str, _) in enumerate(ranked):
                if pos < 6 and int(d) == int(digit_str):
                    rank_success[pos] += 1
                    found = True
                    break
            if not found:
                rank_success[5] += 1  # Count as last position if not found

    for c in failures[:50]:  # Sample failures for efficiency
        actual_num = c['actual_number']
        ranked = c.get('ranked', [])
        if not ranked or isinstance(ranked, dict):
            if isinstance(ranked, dict):
                ranked = list(ranked.items())
            else:
                continue
        for d in actual_num:
            found = False
            for pos, (digit_str, _) in enumerate(ranked):
                if pos < 6 and int(d) == int(digit_str):
                    rank_failure[pos] += 1
                    found = True
                    break
            if not found:
                rank_failure[5] += 1  # Count as last position if not found

    print("  Position | Success % | Failure % | Advantage")
    for pos in range(6):
        total_s = sum(rank_success)
        total_f = sum(rank_failure)
        s_pct = rank_success[pos] / total_s * 100 if total_s else 0
        f_pct = rank_failure[pos] / total_f * 100 if total_f else 0
        adv = s_pct - f_pct
        marker = " <-- Higher in successes!" if adv > 10 else ""
        print(f"  Pos {pos+1}   {s_pct:5.1f}%       {f_pct:5.1f}%     {adv:+5.1f}%{marker}")

    # 6. Look for special patterns in successful cases
    print("\n6. SUCCESS CASE SPECIAL PATTERNS")

    # Pattern A: Cases where confidence drops but still succeeds
    low_conf_success = [c for c in successes if c['confidence'] < 1.5]
    print(f"  Low-confidence (<1.5) successful cases: {len(low_conf_success)}")
    for c in low_conf_success[:3]:
        print(f"    Issue {c['issue']}: conf={c['confidence']:.2f}, sample={c['sample_count']}, actual={c['actual_number']}")

    # Pattern B: High entropy cases (CPT very uniform) that still succeed
    high_entropy_success = [c for c in successes if c['entropy'] > 3.0]
    print(f"\n  High entropy (>3.0) successful cases: {len(high_entropy_success)}")
    for c in high_entropy_success[:3]:
        print(f"    Issue {c['issue']}: entropy={c['entropy']:.3f}, blendW={c['blend_weight']:.3f}")

    # Pattern C: Cases where fusion matters (high blend weight used successfully)
    high_blend_success = [c for c in successes if c['blend_weight'] > 0.35]
    print(f"\n  High blend weight (>0.35) successful cases: {len(high_blend_success)}")
    for c in high_blend_success[:3]:
        print(f"    Issue {c['issue']}: blendW={c['blend_weight']:.3f}, entropy={c['entropy']:.3f}")

    # Save detailed results for further analysis
    output = {
        'successes': successes,
        'failures': failures,
        'rank_success': rank_success,
        'rank_failure': rank_failure,
    }

    with open('v11_pattern_analysis.json', 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False)

    return successes, failures, rank_success, rank_failure


def classify_type(digits):
    c = Counter(digits)
    counts = sorted(c.values(), reverse=True)
    if counts[0] == 3:
        return 'baozi'
    elif counts[0] == 2:
        return 'zu3'
    else:
        return 'zu6'


if __name__ == '__main__':
    filepath = 'pl3开奖历史.txt'

    # Load records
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

    print(f"Loaded {len(draws)} records")

    run_comprehensive_analysis(draws, 60, len(draws)-1)
