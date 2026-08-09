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
    if counts[0] == 3: return 'baozi'
    elif counts[0] == 2: return 'zu3'
    else: return 'zu6'


def parse_file(filepath):
    with open(filepath, 'r', encoding='utf-8') as f: lines = f.readlines()
    draws, records, seen = [], [], set()
    for line in lines:
        if not line.strip(): continue
        parts = line.strip().split()
        if len(parts) < 5: continue
        try:
            issue, d0, d1, d2 = parts[0], int(parts[2]), int(parts[3]), int(parts[4])
            if issue not in seen:
                seen.add(issue)
                draws.append([d0, d1, d2])
                records.append((issue, [d0, d1, d2]))
        except: pass
    return draws, records


def calculate_success_score(c):
    """计算成功特征评分，模仿 Issue 2026150 模式"""
    score = 0

    # 1. CPT-Frequency 前5重合度
    cpt_top5 = set(sorted(c['cpt_probs'].keys(), key=lambda x: c['cpt_probs'][x], reverse=True)[:5])
    freq_top5 = set(sorted(c['freq_scores'].keys(), key=lambda x: c['freq_scores'][x], reverse=True)[:5])
    overlap = len(cpt_top5 & freq_top5)
    score += min(overlap, 5) / 5 * 3

    # 2. 熵值是否理想 (2.5-3.0)
    entropy = c['entropy']
    if 2.5 <= entropy <= 3.0:
        score += 1.0
    elif 2.0 <= entropy < 2.5 or 3.0 < entropy <= 3.5:
        score += 0.5

    # 3. CPT第一第二差距适中
    probs = sorted(c['cpt_probs'].values(), reverse=True)
    if len(probs) >= 2:
        gap = probs[0] - probs[1]
        if 0.3 <= gap <= 1.0:
            score += 1.0
        elif 0.2 <= gap < 0.3 or 1.0 < gap <= 1.5:
            score += 0.5
    else:
        score += 0.5

    # 4. 命中数字在排名中位置靠前
    actual_nums = [int(d) for d in c['actual_number']]
    ranked = c['ranked']
    pos_sum, pos_count = 0, 0
    for digit in actual_nums:
        for pos, (digit_str, _) in enumerate(ranked):
            if int(digit_str) == digit:
                pos_sum += pos; pos_count += 1; break
    if pos_count > 0:
        avg_pos = pos_sum / pos_count
        if avg_pos <= 2: score += 1.0
        elif avg_pos <= 4: score += 0.7
        elif avg_pos <= 6: score += 0.4
        else: score += 0.1

    # 5. CPT样本量适中
    sample = c['sample_count']
    if 15 <= sample <= 40:
        score += 1.0
    elif 10 <= sample < 15 or 40 < sample <= 60:
        score += 0.5

    return min(score, 9.0)


def main():
    filepath = 'pl3开奖历史.txt'
    draws, records = parse_file(filepath)
    print(f"加载 {len(draws)} 期数据\n")

    num_periods = 60
    start_idx = len(draws) - 1
    warmup = CURRENT_PARAMS['warmup']
    fb_thresh = CURRENT_PARAMS['fallback_threshold']
    cpt_data = _build_cpt(draws, warmup, fb_thresh)

    cases = []
    for i in range(max(warmup, start_idx - num_periods + 1), min(start_idx + 1, len(draws) - 1)):
        result = predict_6nums(draws, cpt_data, i)
        actual = draws[i]
        ctype = classify_type(actual)
        pred_set = result['top6']
        actual_set = set(actual)
        matched_count = len(actual_set & pred_set)

        all_matched = False
        if ctype == 'zu6': all_matched = actual_set.issubset(pred_set)
        elif ctype == 'zu3': all_matched = set(actual).issubset(pred_set)
        elif ctype == 'baozi': all_matched = actual[0] in pred_set

        case_info = {
            'issue': records[i][0], 'actual_number': ''.join(map(str, actual)),
            'ctype': ctype, 'top6_list': result['nums'], 'confidence': result['confidence'],
            'entropy': result['entropy'], 'sample_count': result['sample_count'],
            'blend_weight': result['blend_weight'], 'matched_count': matched_count,
            'all_matched': all_matched, 'cpt_probs': result['cpt_probs'],
            'freq_scores': result['freq_scores'], 'ranked': result['ranked']
        }
        case_info['success_score'] = calculate_success_score(case_info)
        cases.append(case_info)

    # 排序
    cases.sort(key=lambda x: x['success_score'], reverse=True)

    # 输出前20
    print("=" * 70)
    print("按成功特征评分排序（前20期）")
    print("=" * 70)
    print(f"{'期号':<8} {'类型':<5} {'实际':<6} {'置信度':>8} {'熵值':>6} {'样本':>4} {'成功分':>5} {'命中数':>5}")
    print("-" * 50)

    high_score = []
    for c in cases[:30]:
        marker = "***" if c['success_score'] >= 5.5 else ""
        if c['success_score'] >= 5.5:
            high_score.append(c)
        print(f"{c['issue']:<8} {c['ctype']:<5} {c['actual_number']:<6} {c['confidence']:>8.4f} {c['entropy']:.3f} {c['sample_count']:<4} {c['success_score']:>5.1f}{marker} ({c['matched_count']}/3)")

    print(f"\n分析 {len(cases)} 期，高评分案例 (score>=5.5): {len(high_score)} 期")

    # 统计结果
    hi_hits = sum(1 for c in high_score if c['all_matched'])
    hi_total = len(high_score)
    all_hits = sum(1 for c in cases if c['all_matched'])

    print("\n=== 关键结果 ===")
    print(f"高评分案例命中率: {hi_hits}/{hi_total} = {hi_hits/hi_total*100:.1f}%")
    print(f"所有案例平均命中率: {all_hits}/{len(cases)} = {all_hits/len(cases)*100:.1f}%")

    # 查找 Issue 2026150
    for c in cases:
        if c['issue'] == '2026150':
            print(f"\n=== Issue 2026150 (原成功案例) 详细数据 ===")
            print(f"预测6码: {c['top6_list']}")
            print(f"实际开奖: {c['actual_number']}")
            print(f"置信度: {c['confidence']}, 熵值: {c['entropy']}, CPT样本: {c['sample_count']}")
            cpt_top5 = set(sorted(c['cpt_probs'].keys(), key=lambda x: c['cpt_probs'][x], reverse=True)[:5])
            freq_top5 = set(sorted(c['freq_scores'].keys(), key=lambda x: c['freq_scores'][x], reverse=True)[:5])
            overlap = len(cpt_top5 & freq_top5)
            print(f"CPT/频率前5重合: {overlap}")
            print(f"成功特征评分: {c['success_score']:.1f}")
            print(f"是否全中: {c['all_matched']}")
            break

    # 展示高评分成功的案例详情
    successful_high = [c for c in high_score if c['all_matched']]
    if successful_high:
        print(f"\n=== 高评分且命中的成功案例 ===")
        for c in successful_high[:3]:
            print(f"Issue {c['issue']} ({c['actual_number']}): 成功率={c['success_score']:.1f}, 6码={c['top6_list']}")

    # 保存结果
    output = {
        'total_cases': len(cases), 'high_score_count': len(high_score),
        'high_score_hit_rate': hi_hits/hi_total if hi_total else 0,
        'overall_hit_rate': all_hits/len(cases),
        'cases': cases
    }
    with open('strategy_backtest_results.json', 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False)

    print(f"\n结果已保存到 strategy_backtest_results.json")


if __name__ == '__main__':
    main()
