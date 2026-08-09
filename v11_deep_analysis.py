# -*- coding: utf-8 -*-
"""
v11 pattern discovery - Deep dive into what makes predictions successful
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'pl3'))

from collections import Counter, defaultdict
import math
import json
from predictor_v10 import CURRENT_PARAMS, _build_cpt, predict_6nums


def classify_type(digits):
    c = Counter(digits)
    counts = sorted(c.values(), reverse=True)
    if counts[0] == 3:
        return 'baozi'
    elif counts[0] == 2:
        return 'zu3'
    else:
        return 'zu6'


def run_deep_analysis(draws, num_periods=100, start_idx=None):
    """Deep dive analysis comparing all predicted periods"""
    if start_idx is None:
        start_idx = len(draws) - 1

    warmup = CURRENT_PARAMS['warmup']
    fb_thresh = CURRENT_PARAMS['fallback_threshold']
    cpt_data = _build_cpt(draws, warmup, fb_thresh)

    all_cases = []

    print("Running deep backward analysis...\n")

    for i in range(max(warmup, start_idx - num_periods + 1), min(start_idx + 1, len(draws) - 1)):
        result = predict_6nums(draws, cpt_data, i)
        actual = draws[i]
        ctype = classify_type(actual)
        pred_set = result['top6']  # This is already a set
        actual_set = set(actual)
        matched_count = len(actual_set & pred_set)

        all_matched = False
        if ctype == 'zu6':
            all_matched = actual_set.issubset(pred_set)
        elif ctype == 'zu3':
            unique_digits = set(actual)
            all_matched = unique_digits.issubset(pred_set)
        elif ctype == 'baozi':
            all_matched = actual[0] in pred_set

        case_info = {
            'period': i,
            'issue': records[i][0] if i < len(records) else str(i),
            'actual_number': ''.join(map(str, actual)),
            'actual_type': ctype,
            'all_matched': all_matched,
            'confidence': result['confidence'],
            'sample_count': result['sample_count'],
            'entropy': result['entropy'],
            'blend_weight': result['blend_weight'],
            'matched_count': matched_count,
            'cpt_probs': dict(result['cpt_probs']),
            'freq_scores': dict(result['freq_scores']),
            'fused_scores': dict(result['scores']),
            'ranked': [(str(d), round(v, 4)) for d, v in result['ranked']],
            'top6_list': result['nums'],
        }
        all_cases.append(case_info)

    successes = [c for c in all_cases if c['all_matched']]
    failures = [c for c in all_cases if not c['all_matched']]

    print(f"Total: {len(all_cases)}, Successes: {len(successes)}, Failures: {len(failures)}")

    # Analysis 1: Look at probability gap between top digit and others
    print("\n" + "=" * 80)
    print("DEEP PATTERN ANALYSIS FOR v11")
    print("=" * 80)

    # 1. Probability gap analysis - how much better is top digit than second?
    print("\n--- 1. Probability Gap in CPT (Top vs Second) ---")
    success_gaps = []
    failure_gaps = []

    for c in successes:
        probs = list(c['cpt_probs'].values())
        probs_sorted = sorted(probs, reverse=True)
        gap = probs_sorted[0] - probs_sorted[1] if len(probs_sorted) > 1 else 0
        success_gaps.append(gap)

    for c in failures[:100]:
        probs = list(c['cpt_probs'].values())
        probs_sorted = sorted(probs, reverse=True)
        gap = probs_sorted[0] - probs_sorted[1] if len(probs_sorted) > 1 else 0
        failure_gaps.append(gap)

    if success_gaps and failure_gaps:
        print(f"Success cases: avg_gap={sum(success_gaps)/len(success_gaps):.4f}, std={math.sqrt(sum((x-sum(success_gaps)/len(success_gaps))**2 for x in success_gaps)/len(success_gaps)):.4f}")
        print(f"Failure cases:  avg_gap={sum(failure_gaps)/len(failure_gaps):.4f}, std={math.sqrt(sum((x-sum(failure_gaps)/len(failure_gaps))**2 for x in failure_gaps)/len(failure_gaps)):.4f}")

    # 2. Frequency-CPT consistency check
    # When CPT and v7 frequency agree on top digits, does it lead to success?
    print("\n--- 2. CPT vs Frequency Agreement on Top Digits ---")
    agreement_success = []
    agreement_failure = []

    for c in successes:
        # Count how many top 3 CPT digits also appear in top 3 freq scores
        cpt_top3 = sorted(c['cpt_probs'].keys(), key=lambda x: c['cpt_probs'][x], reverse=True)[:3]
        freq_top3 = sorted(c['freq_scores'].keys(), key=lambda x: c['freq_scores'][x], reverse=True)[:3]
        agreement = len(set(cpt_top3) & set(freq_top3))
        agreement_success.append(agreement)

    for c in failures[:100]:
        cpt_top3 = sorted(c['cpt_probs'].keys(), key=lambda x: c['cpt_probs'][x], reverse=True)[:3]
        freq_top3 = sorted(c['freq_scores'].keys(), key=lambda x: c['freq_scores'][x], reverse=True)[:3]
        agreement = len(set(cpt_top3) & set(freq_top3))
        agreement_failure.append(agreement)

    if agreement_success and agreement_failure:
        print(f"Success cases: avg_agreement={sum(agreement_success)/len(agreement_success):.2f}")
        print(f"Failure cases: avg_agreement={sum(agreement_failure)/len(agreement_failure):.2f}")

    # 3. Check if fusion helps in high entropy cases
    print("\n--- 3. High Entropy Cases - Does Fusion Help? ---")
    high_entropy_cases = [c for c in all_cases if c['entropy'] > 3.0]
    if high_entropy_cases:
        high_entropy_success = [c for c in high_entropy_cases if c['all_matched']]
        high_entropy_failure = [c for c in high_entropy_cases if not c['all_matched']]
        print(f"High entropy (>3.0): {len(high_entropy_cases)} total, {len(high_entropy_success)} success, {len(high_entropy_failure)} failure")
        print(f"  Success rate in high entropy: {len(high_entropy_success)/len(high_entropy_cases)*100:.1f}%")

        # Check blend weights for these
        if high_entropy_success:
            print(f"  Success avg blendW: {sum(c['blend_weight'] for c in high_entropy_success)/len(high_entropy_success):.3f}")
        if high_entropy_failure:
            print(f"  Failure avg blendW: {sum(c['blend_weight'] for c in high_entropy_failure)/len(high_entropy_failure):.3f}")

    # 4. Pattern: Successful cases where prediction digits are "spread out" not clustered
    print("\n--- 4. Diversity of Predicted Top-6 ---")
    diversity_success = []
    diversity_failure = []

    for c in successes:
        # Count how many distinct BS patterns in the 6 predicted digits
        div = len(set(c['top6_list'])) % 3  # Simple diversity measure
        diversity_success.append(div)

    for c in failures[:100]:
        div = len(set(c['top6_list'])) % 3
        diversity_failure.append(div)

    if diversity_success and diversity_failure:
        print(f"Success cases: avg_diversity={sum(diversity_success)/len(diversity_success):.2f}")
        print(f"Failure cases: avg_diversity={sum(diversity_failure)/len(diversity_failure):.2f}")

    # 5. Analysis of fused score distribution
    print("\n--- 5. Fused Score Spread (Variance among top-6) ---")
    fuse_var_success = []
    fuse_var_failure = []

    for c in successes:
        scores = list(c['fused_scores'].values())
        mean_score = sum(scores) / len(scores)
        variance = sum((s - mean_score) ** 2 for s in scores) / len(scores)
        fuse_var_success.append(variance)

    for c in failures[:100]:
        scores = list(c['fused_scores'].values())
        mean_score = sum(scores) / len(scores)
        variance = sum((s - mean_score) ** 2 for s in scores) / len(scores)
        fuse_var_failure.append(variance)

    if fuse_var_success and fuse_var_failure:
        print(f"Success cases: avg_var={sum(fuse_var_success)/len(fuse_var_success):.6f}")
        print(f"Failure cases:  avg_var={sum(fuse_var_failure)/len(fuse_var_failure):.6f}")

    # 6. Key insight: Look at digit distribution in predicted top-6 vs actual
    print("\n--- 6. Digit Overlap Statistics ---")
    overlap_success = []
    overlap_failure = []

    for c in successes:
        overlap = len(set(c['actual_number']) & set(c['top6_list']))
        overlap_success.append(overlap)

    for c in failures[:100]:
        overlap = len(set(c['actual_number']) & set(c['top6_list']))
        overlap_failure.append(overlap)

    print(f"Success cases: avg_overlap={sum(overlap_success)/len(overlap_success):.2f} digits")
    print(f"Failure cases:  avg_overlap={sum(overlap_failure)/len(overlap_failure):.2f} digits")

    # Save detailed data
    output = {
        'all_cases': all_cases,
        'successes': successes,
        'failures': failures,
    }

    with open('v11_deep_analysis.json', 'w', encoding='utf-8') as f:
        # Convert non-serializable objects
        def serialize_case(case):
            return {k: (list(v.items()) if isinstance(v, dict) else v) for k, v in case.items()}

        serialized = {
            'all_cases': [serialize_case(c) for c in all_cases],
            'successes': [serialize_case(c) for c in successes],
            'failures': [serialize_case(c) for c in failures],
        }
        json.dump(serialized, f, ensure_ascii=False)

    return all_cases, successes, failures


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

    run_deep_analysis(draws, 60, len(draws)-1)
