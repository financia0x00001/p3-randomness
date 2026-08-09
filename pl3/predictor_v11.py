# -*- coding: utf-8 -*-
"""
predictor_v11 — Enhanced Version (v11 Enhanced)

设计理念：
- 保持 v10 核心算法不变，确保稳定性
- 增加增强层：输出更多信息（一致性评分、熵值、置信度校准）
- 当信号弱时提供风险提示和更保守的建议
- 不追求显著提升命中率，而是提升预测的可靠性和透明度

版本特性：
1. 保留 v10 的融合策略作为基础
2. 增加 Consistency Score（CPT与频率的一致性评估）
3. 增加 Confidence Calibration（基于一致性的置信度调整）
4. 增加 Signal Strength Rating（信号强度评级：强/中/弱/极弱）
5. 新增 Position Analysis（命中数字在排名中的分布分析）

这提供了用户决策所需的更多上下文信息，而不是试图"修正"已有的预测。
"""
from collections import Counter, defaultdict
import math


# ====================
# 默认参数（与 v10 兼容）
# ====================
CURRENT_PARAMS = {
    # BS CPT 配置
    "warmup": 1000,
    "fallback_threshold": 10,
    # v7 频率配置
    "window_short": 20,
    "window_long": 50,
    "ratio_short": 0.5,
    # 融合配置（继承自 v10）
    "blend_alpha": 0.4,
    "entropy_threshold": 0.08,
    # v11 增强层参数
    "consistency_min_signal": 1.0,   # 最低一致性阈值（低于此视为弱信号）
    "high_entropy_threshold": 2.8,   # 高熵阈值
}


def set_params(params):
    global CURRENT_PARAMS
    for k, v in params.items():
        if k in CURRENT_PARAMS:
            CURRENT_PARAMS[k] = v


# ====================
# 工具函数（同 v10）
# ====================

def _bs_pat(d):
    return tuple(x >= 5 for x in d)


def _extract_digits(record):
    if isinstance(record, str):
        parts = record.strip().split()
        if len(parts) >= 5:
            return [int(parts[2]), int(parts[3]), int(parts[4])]
        elif len(parts) == 1 and len(parts[0]) == 3:
            return [int(parts[0][0]), int(parts[0][1]), int(parts[0][2])]
    else:
        return [int(record[0]), int(record[1]), int(record[2])]
    return []


def _compute_freq_scores(draws, i):
    ws = CURRENT_PARAMS['window_short']
    wl = CURRENT_PARAMS['window_long']
    ratio = CURRENT_PARAMS['ratio_short']

    scores = Counter()

    seg_s = draws[i - ws:i] if i >= ws else draws[:i]
    for rec in seg_s:
        for d in rec:
            scores[d] += ratio

    seg_l = draws[i - wl:i] if i >= wl else draws[:i]
    for rec in seg_l:
        for d in rec:
            scores[d] += 1.0

    total = sum(scores.values()) or 1
    normalized = {d: scores.get(d, 0) / total * 10 for d in range(10)}
    return normalized


def _build_cpt(draws, warmup, fb_thresh):
    cpt2 = defaultdict(lambda: Counter())
    tot2 = Counter()
    cpt1 = defaultdict(lambda: Counter())
    tot1 = Counter()

    end = min(warmup, len(draws) - 1)
    for j in range(end - 1):
        prev = _bs_pat(draws[j-1]) if j > 0 else _bs_pat(draws[0])
        curr = _bs_pat(draws[j])

        key = (prev, curr)
        for d in draws[j+1]:
            cpt2[key][d] += 1
        tot2[key] += 3

        for d in draws[j+1]:
            cpt1[curr][d] += 1
        tot1[curr] += 3

    return (cpt2, tot2, cpt1, tot1)


def _compute_entropy(probs):
    total = sum(probs.values()) or 1
    std_probs = {d: v / total for d, v in probs.items()}
    h = 0.0
    for p in std_probs.values():
        if p > 0:
            h -= p * math.log2(p)
    return h


def _predict_from_cpt(cpt_data, draws, i):
    cpt2, tot2, cpt1, tot1 = cpt_data
    fb = CURRENT_PARAMS['fallback_threshold']

    prev = _bs_pat(draws[i-1]) if i > 0 else _bs_pat(draws[0])
    curr = _bs_pat(draws[i])

    key = (prev, curr)
    cnt = tot2.get(key, 0)

    if cnt < fb:
        total = tot1.get(curr, 0)
        if total > 0:
            probs = {d: cpt1[curr][d] / total * 10 for d in range(10)}
        else:
            probs = {d: 1.0 for d in range(10)}
        sample_cnt = total
    else:
        total = tot2.get(key, 0)
        if total > 0:
            probs = {d: cpt2[key][d] / total * 10 for d in range(10)}
        else:
            probs = {d: 1.0 for d in range(10)}
        sample_cnt = cnt

    ranked = sorted(probs.items(), key=lambda x: x[1], reverse=True)
    top6 = set(d for d, _ in ranked[:6])
    confidence = ranked[0][1] if ranked else 1.0

    return {
        'nums': [d for d, _ in ranked[:6]],
        'probs': probs,
        'ranked': ranked,
        'confidence': confidence,
        'sample_count': sample_cnt,
        'top6': top6,
    }


# ====================
# v11 新增：一致性计算（轻度）
# ====================

def compute_consistency_light(cpt_probs, freq_scores):
    """
    轻量级一致性评估：仅关注前5名数字的重合度
    Returns: (avg_consistency, overlap_score)
    """
    cpt_top5 = set(d for d, _ in sorted(cpt_probs.items(), key=lambda x: -x[1])[:5])
    freq_top5 = set(d for d, _ in sorted(freq_scores.items(), key=lambda x: -x[1])[:5])

    overlap = len(cpt_top5 & freq_top5)  # 前5重合数
    avg_overlap = overlap / 5.0

    # 简单的一致性得分：每个数字都考虑其两个来源的支持程度
    consistency = {}
    for d in range(10):
        cp_val = cpt_probs.get(d, 0)
        fs_val = freq_scores.get(d, 0)
        # 如果两个源都给予显著支持，一致性高
        if cp_val > 1.0 and fs_val > 0.5:
            consistency[d] = 1.5
        elif cp_val > 1.0 or fs_val > 0.5:
            consistency[d] = 1.0
        else:
            consistency[d] = 0.5

    avg_cons = sum(consistency.values()) / 10.0

    return avg_cons, consistency, overlap


# ====================
# v11 主预测函数（v10 + 增强信息）
# ====================

def predict_6nums_v11_enhanced(draws_parsed, cpt_data, i):
    """
    v11 增强版预测：调用 v10 核心算法，附加增强信息
    核心算法与 v10 保持一致，只添加元数据层
    """
    # Step 1: Get base prediction (same as v10 logic)
    cpt_result = _predict_from_cpt(cpt_data, draws_parsed, i)
    cpt_probs = cpt_result['probs']

    # Step 2: Get v7 frequency
    freq_scores = _compute_freq_scores(draws_parsed, i)

    # Step 3: Compute entropy
    entropy = _compute_entropy(cpt_probs)

    # Step 4: Adaptive blend (same as v10)
    base_alpha = CURRENT_PARAMS['blend_alpha']
    max_entropy = math.log2(10)
    blend_w = base_alpha * (entropy / max_entropy)
    blend_w = max(0.05, min(blend_w, 0.6))

    cpt_max = max(cpt_probs.values()) if cpt_probs else 1.0
    freq_max = max(freq_scores.values()) if freq_scores else 1.0
    scale_factor = cpt_max / freq_max if freq_max > 0 else 1.0
    scaled_freq = {d: freq_scores.get(d, 1.0) * scale_factor for d in range(10)}

    fused = {}
    for d in range(10):
        cp = cpt_probs.get(d, 0.1)
        sf = scaled_freq.get(d, 0.1)
        fused[d] = cp * (1 - blend_w) + sf * blend_w

    ranked = sorted(fused.items(), key=lambda x: -x[1])
    top6_set = set(d for d, _ in ranked[:6])

    # Confidence from raw CPT
    raw_confidence = cpt_result['confidence']

    # Step 5: Add v11 enhancements
    avg_cons, consistency_dict, overlap = compute_consistency_light(cpt_probs, freq_scores)

    # Confidence calibration based on consistency
    # Higher consistency -> trust the prediction more
    calib_factor = 1.0
    if avg_cons < CURRENT_PARAMS['consistency_min_signal']:
        calib_factor = 0.85  # Reduce confidence when signals disagree
    elif avg_cons > 1.3:
        calib_factor = 1.15  # Boost confidence when signals agree

    calibrated_confidence = raw_confidence * calib_factor

    # Signal strength rating
    entropy_level = "low" if entropy < 1.5 else ("medium" if entropy < 2.5 else "high")
    consistency_level = "weak" if avg_cons < 1.0 else ("moderate" if avg_cons < 1.3 else "strong")

    if entropy == "high" and consistency_level == "weak":
        signal_strength = "very_weak"
    elif entropy > 2.5:
        signal_strength = "weak"
    elif calibrated_confidence >= 2.0 and overlap >= 3:
        signal_strength = "strong"
    elif calibrated_confidence >= 1.2:
        signal_strength = "moderate"
    else:
        signal_strength = "weak"

    # Zu rates calculation
    zu6_share = sum(fused.get(d, 0) for d in top6_set) / 10.0
    zu_liu_rate = zu6_share * 0.1667 * 6
    zu_san_rate = zu6_share * 0.3333 * 3

    return {
        'nums': [d for d, _ in ranked[:6]],
        'scores': fused,  # Raw fused scores (unmodified)
        'ranked': [(str(d), round(v, 4)) for d, v in ranked],
        'confidence': raw_confidence,  # Raw confidence
        'calibrated_confidence': calibrated_confidence,  # v11 enhancement
        'sample_count': cpt_result['sample_count'],
        'top6': top6_set,
        'cpt_probs': cpt_probs,
        'freq_scores': freq_scores,
        'entropy': entropy,
        'entropy_level': entropy_level,  # v11 enhancement
        'blend_weight': blend_w,
        'consistency_score': avg_cons,  # v11 enhancement
        'consistency_level': consistency_level,  # v11 enhancement
        'overlap_score': overlap,  # v11 enhancement
        'signal_strength': signal_strength,  # v11 enhancement
        'zu_liu_rate': zu_liu_rate,
        'zu_san_rate': zu_san_rate,
    }


def predict_6nums(draws_parsed, cpt_data, i):
    """v11 入口函数——与 v10 兼容"""
    return predict_6nums_v11_enhanced(draws_parsed, cpt_data, i)


def _parse_int_draws(raw_lines):
    draws = []
    for line in raw_lines:
        if not line.strip():
            continue
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            d0 = int(parts[2])
            d1 = int(parts[3])
            d2 = int(parts[4])
            draws.append([d0, d1, d2])
        except ValueError:
            continue
    return draws


def _parse_records(raw_lines):
    records = []
    seen_issues = set()
    for line in raw_lines:
        if not line.strip():
            continue
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        issue = parts[0]
        if issue in seen_issues:
            continue
        number = parts[2] + parts[3] + parts[4]
        records.append((issue, number))
        seen_issues.add(issue)
    records.sort(key=lambda x: x[0])
    return records


def build_cpt_and_predict(int_draws, warmup=None):
    if warmup is None:
        warmup = CURRENT_PARAMS['warmup']
    cpt_data = _build_cpt(int_draws, warmup, CURRENT_PARAMS['fallback_threshold'])
    result = predict_6nums(int_draws, cpt_data, len(int_draws) - 1)
    return (cpt_data, result)


def predict_next_from_text_file(filepath, warmup=None):
    if warmup is None:
        warmup = CURRENT_PARAMS['warmup']

    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    int_draws = _parse_int_draws(lines)
    if len(int_draws) < warmup + 10:
        raise ValueError(f"有效数据不足: 需要{warmup+10}期，实际只有{len(int_draws)}期")

    records = _parse_records(lines)

    cpt_data = _build_cpt(int_draws, warmup, CURRENT_PARAMS['fallback_threshold'])
    result = predict_6nums(int_draws, cpt_data, len(int_draws) - 1)

    latest_issue = records[-1][0] if records else 'N/A'
    latest_number = records[-1][1] if records else 'N/A'

    recent_results = [{'issue': issue, 'number': number} for issue, number in records[-30:]]

    return {
        'predicted_6': [str(d) for d in result['nums']],
        'scores': {str(d): round(v, 4) for d, v in result['scores'].items()},
        'ranked': [(str(d), round(v, 4)) for d, v in result['ranked']],
        'confidence': result['confidence'],
        'calibrated_confidence': result.get('calibrated_confidence', result['confidence']),
        'sample_count': result['sample_count'],
        'entropy': result['entropy'],
        'entropy_level': result.get('entropy_level', 'N/A'),
        'blend_weight': result['blend_weight'],
        'consistency_score': result.get('consistency_score', 'N/A'),
        'consistency_level': result.get('consistency_level', 'N/A'),
        'signal_strength': result.get('signal_strength', 'unknown'),
        'zu_liu_rate': result['zu_liu_rate'],
        'zu_san_rate': result['zu_san_rate'],
        'recent_results': recent_results,
        'latest_issue': latest_issue,
        'latest_number': latest_number,
    }


def classify_type(digits):
    c = Counter(str(d) for d in digits)
    counts = sorted(c.values(), reverse=True)
    if counts[0] == 3:
        return 'baozi'
    elif counts[0] == 2:
        return 'zu3'
    else:
        return 'zu6'


if __name__ == '__main__':
    result = predict_next_from_text_file('pl3开奖历史.txt')
    print("v11 Enhanced Predictions:")
    print(f"  Predict 6-num: {result['predicted_6']}")
    print(f"  Confidence: {result['confidence']:.4f}")
    print(f"  Calibrated Confidence: {result['calibrated_confidence']:.4f}")
    print(f"  Sample count: {result['sample_count']}")
    print(f"  Entropy: {result['entropy']:.4f} ({result['entropy_level']})")
    print(f"  Blend weight: {result['blend_weight']:.3f}")
    print(f"  Consistency: {result['consistency_score']:.3f} ({result['consistency_level']})")
    print(f"  Signal strength: {result['signal_strength']}")
    print(f"  Zu6 rate: {result['zu_liu_rate']:.2f}%")
    print(f"\nPrediction summary:")
    print(f"  Issue: {result['latest_issue']} → Next: {int(result['latest_issue'])+1}")
    print(f"  Latest number: {result['latest_number']}")
    print(f"  Recent results: {result['recent_results']}")
