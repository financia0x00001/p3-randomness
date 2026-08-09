# -*- coding: utf-8 -*-
"""
predictor_v12 — Success Feature Scoring Model

v12 builds on v10/v11 fusion architecture (BS CPT + v7 frequency blending) by adding
a "success_score" system that evaluates each prediction against known success patterns
from historical analysis.
"""

from collections import Counter, defaultdict
import math


# ====================
# Default parameters (including new v12 success scoring params)
# ====================
CURRENT_PARAMS = {
    # BS CPT配置
    "warmup": 1000,
    "fallback_threshold": 10,
    # v7频率配置
    "window_short": 20,
    "window_long": 50,
    "ratio_short": 0.5,
    # 融合配置
    "blend_alpha": 0.4,       # v7频率权重（0=纯CPT，1=纯v7）
    "entropy_threshold": 0.08, # 熵阈值，超过此值增加v7权重
    # v12 success scoring parameters
    "ideal_entropy_low": 2.5,      # Lower bound of ideal entropy range
    "ideal_entropy_high": 3.0,     # Upper bound of ideal entropy range
    "min_sample_count_for_success": 15,  # Minimum samples for reliable estimation
    "top_k_overlap_for_success": 5,  # Number of top positions to check for overlap
}


def set_params(params):
    """更新当前模型参数"""
    global CURRENT_PARAMS
    for k, v in params.items():
        if k in CURRENT_PARAMS:
            CURRENT_PARAMS[k] = v


# ====================
# Tool functions (same as v10)
# ====================

def _bs_pat(d):
    """将单个开奖的三个数字转换为Big/Small模式"""
    return tuple(x >= 5 for x in d)


def _compute_freq_scores(draws, i):
    """计算v7频率分数"""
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
    """构建双期BS CPT + 单期fallback CPT"""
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
    """计算概率分布的熵（越高越均匀）"""
    total = sum(probs.values()) or 1
    std_probs = {d: v / total for d, v in probs.items()}
    h = 0.0
    for p in std_probs.values():
        if p > 0:
            h -= p * math.log2(p)
    return h


def _predict_from_cpt(cpt_data, draws, i):
    """从CPT获取top-6预测和概率"""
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
# v11 Consistency computation (lightweight)
# ====================

def compute_consistency_light(cpt_probs, freq_scores):
    """轻量级一致性评估：仅关注前5名数字的重合度"""
    cpt_top5 = set(d for d, _ in sorted(cpt_probs.items(), key=lambda x: -x[1])[:5])
    freq_top5 = set(d for d, _ in sorted(freq_scores.items(), key=lambda x: -x[1])[:5])
    overlap = len(cpt_top5 & freq_top5)
    avg_overlap = overlap / 5.0
    consistency = {}
    for d in range(10):
        cp_val = cpt_probs.get(d, 0)
        fs_val = freq_scores.get(d, 0)
        if cp_val > 1.0 and fs_val > 0.5:
            consistency[d] = 1.5
        elif cp_val > 1.0 or fs_val > 0.5:
            consistency[d] = 1.0
        else:
            consistency[d] = 0.5
    avg_cons = sum(consistency.values()) / 10.0
    return avg_cons, consistency, overlap


# ====================
# v12 Success Scoring System (NEW)
# ====================

def _compute_cpt_frequency_overlap(cpt_probs, freq_scores):
    """Compute CPT-frequency overlap score for top-k positions."""
    k = CURRENT_PARAMS['top_k_overlap_for_success']
    cpt_topk = set(d for d, _ in sorted(cpt_probs.items(), key=lambda x: -x[1])[:k])
    freq_topk = set(d for d, _ in sorted(freq_scores.items(), key=lambda x: -x[1])[:k])
    overlap = len(cpt_topk & freq_topk)
    return overlap, overlap / k if k > 0 else 0


def compute_success_features(cpt_result, freq_scores, entropy):
    """
    Compute all features used in success scoring.
    Each feature is normalized to 0-1 range based on characteristics of successful predictions.
    """
    features = {}

    # Feature 1: CPT-Frequency overlap in top k (higher is better)
    overlap, overlap_score = _compute_cpt_frequency_overlap(cpt_result['probs'], freq_scores)
    features['overlap'] = overlap_score

    # Feature 2: Entropy in ideal range (2.5-3.0)
    ideal_low = CURRENT_PARAMS['ideal_entropy_low']
    ideal_high = CURRENT_PARAMS['ideal_entropy_high']
    if entropy <= ideal_low:
        entropy_score = max(0.3, min(1.0, 1.0 - (ideal_low - entropy) / ideal_low)) if ideal_low > 0 else 0.5
    elif entropy >= ideal_high:
        entropy_score = max(0.3, min(1.0, 1.0 - (entropy - ideal_high) / (math.log2(10) - ideal_high)))
    else:
        edge_range = ideal_high - ideal_low
        dist_to_edge = max(abs(entropy - ideal_low), abs(entropy - ideal_high))
        entropy_score = 1.0 - (dist_to_edge / edge_range) if edge_range > 0 else 1.0
    features['entropy'] = entropy_score

    # Feature 3: Sample count adequacy
    sample_cnt = cpt_result['sample_count']
    if sample_cnt < 5:
        features['samples'] = 0.3
    elif sample_cnt < 15:
        features['samples'] = 0.3 + (sample_cnt - 5) / 10 * 0.4
    elif sample_cnt < 30:
        features['samples'] = 0.7 + (sample_cnt - 15) / 15 * 0.25
    else:
        features['samples'] = 1.0

    # Feature 4: Blend weight alignment (successful cases typically use moderate blend weights)
    blend_w = CURRENT_PARAMS['blend_alpha'] * (entropy / math.log2(10))
    blend_w = max(0.05, min(blend_w, 0.6))
    if 0.28 <= blend_w <= 0.42:
        features['blend'] = 1.0
    elif blend_w < 0.28:
        features['blend'] = max(0.4, min(1.0, 1.0 - (0.28 - blend_w) / 0.28))
    else:
        features['blend'] = max(0.4, min(1.0, 1.0 - (blend_w - 0.42) / 0.18))

    # Feature 5: Combined significance (digits getting attention from both sources)
    combined_significance = 0.0
    for d in range(10):
        cp_val = cpt_result['probs'].get(d, 0)
        fs_val = freq_scores.get(d, 0)
        if cp_val > 1.0 and fs_val > 0.5:
            combined_significance += 1.5
        elif cp_val > 1.0 or fs_val > 0.5:
            combined_significance += 1.0
    features['significance'] = min(1.0, combined_significance / 10.0)

    return features


def compute_success_score(features):
    """Compute composite success score from individual feature scores."""
    weights = {'overlap': 0.30, 'entropy': 0.25, 'significance': 0.20, 'samples': 0.15, 'blend': 0.10}
    total_w = sum(weights.values())
    weighted_sum = sum(features.get(k, 0) * weights[k] for k in features)
    return weighted_sum / total_w


def calibrate_confidence(raw_confidence, success_score, entropy):
    """Calibrate raw confidence using success score and additional factors."""
    conf_adj = 0.7 + 0.6 * success_score
    if entropy < 1.5 and success_score < 0.5:
        conf_adj *= 0.85
    if entropy > 3.0 and success_score < 0.5:
        conf_adj *= 0.8
    return max(0.5, min(5.0, raw_confidence * conf_adj))


# ====================
# Adaptive blend (same as v10)
# ====================

def _adaptive_blend(cpt_probs, freq_scores, entropy):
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
    return fused, blend_w


# ====================
# v12 Prediction Function (Core Algorithm)
# ====================

def predict_6nums(draws_parsed, cpt_data, i):
    """
    v12 Prediction: BS CPT + v7 frequency blending with success scoring.
    Returns extended result with success_score and enhanced betting recommendations.
    """
    # Step 1: Get CPT prediction
    cpt_result = _predict_from_cpt(cpt_data, draws_parsed, i)
    cpt_probs = cpt_result['probs']

    # Step 2: Get v7 frequency scores
    freq_scores = _compute_freq_scores(draws_parsed, i)

    # Step 3: Compute entropy
    entropy = _compute_entropy(cpt_probs)

    # Step 4: Adaptive blend
    fused, blend_w = _adaptive_blend(cpt_probs, freq_scores, entropy)

    # Step 5: Sort and get top 6
    ranked = sorted(fused.items(), key=lambda x: -x[1])
    top6_set = set(d for d, _ in ranked[:6])
    raw_confidence = cpt_result['confidence']

    # Step 6: Compute consistency (v11 enhancement)
    avg_cons, consistency_dict, overlap = compute_consistency_light(cpt_probs, freq_scores)

    # Step 7: Compute success features and score (v12 addition)
    features = compute_success_features(cpt_result, freq_scores, entropy)
    success_score = compute_success_score(features)

    # Step 8: Calibrated confidence
    calibrated_confidence = calibrate_confidence(raw_confidence, success_score, entropy)

    # Signal strength rating
    entropy_level = "low" if entropy < 1.5 else ("medium" if entropy < 2.5 else "high")
    consistency_level = "weak" if avg_cons < 1.0 else ("moderate" if avg_cons < 1.3 else "strong")

    if success_score >= 0.7 and CURRENT_PARAMS['ideal_entropy_low'] <= entropy <= CURRENT_PARAMS['ideal_entropy_high'] and overlap >= 3:
        signal_strength = "strong"
    elif success_score >= 0.5 and cpt_result['sample_count'] >= CURRENT_PARAMS['min_sample_count_for_success']:
        signal_strength = "moderate"
    elif success_score >= 0.3 and entropy < 3.5:
        signal_strength = "weak"
    else:
        signal_strength = "very_weak"

    # Zu rates calculation
    zu6_share = sum(fused.get(d, 0) for d in top6_set) / 10.0
    zu_liu_rate = zu6_share * 0.1667 * 6
    zu_san_rate = zu6_share * 0.3333 * 3

    # Betting recommendation based on success score
    cost_per_bet = 40
    if success_score < 0.3:
        bet_recommendation = {"action": "skip", "amount": 0, "reason": "Success score too low; prediction does not match successful patterns"}
    elif success_score < 0.5:
        bet_recommendation = {"action": "entertain", "amount": cost_per_bet // 2, "reason": "Low success score; entertain with minimal stake"}
    elif success_score < 0.7:
        if cpt_result['sample_count'] >= 15:
            bet_recommendation = {"action": "recommend", "amount": cost_per_bet, "reason": "Moderate success; standard bet appropriate"}
        else:
            bet_recommendation = {"action": "entertain", "amount": cost_per_bet // 2, "reason": "Moderate score but limited sample; lighter bet"}
    else:
        if CURRENT_PARAMS['ideal_entropy_low'] <= entropy <= CURRENT_PARAMS['ideal_entropy_high']:
            bet_recommendation = {"action": "strong_recommend", "amount": cost_per_bet, "reason": "High success score within ideal entropy range; confident bet recommended"}
        else:
            bet_recommendation = {"action": "recommend", "amount": cost_per_bet, "reason": "High success score but entropy outside optimal range; proceed with caution"}

    return {
        'nums': [d for d, _ in ranked[:6]],
        'scores': fused,
        'ranked': [(str(d), round(v, 4)) for d, v in ranked],
        'confidence': raw_confidence,
        'calibrated_confidence': calibrated_confidence,
        'success_score': round(success_score, 4),
        'features': {k: round(v, 4) for k, v in features.items()},
        'sample_count': cpt_result['sample_count'],
        'top6': top6_set,
        'cpt_probs': cpt_probs,
        'freq_scores': freq_scores,
        'entropy': round(entropy, 4),
        'entropy_level': entropy_level,
        'blend_weight': blend_w,
        'consistency_score': round(avg_cons, 4),
        'consistency_level': consistency_level,
        'overlap_score': overlap,
        'signal_strength': signal_strength,
        'zu_liu_rate': zu_liu_rate,
        'zu_san_rate': zu_san_rate,
        'bet_recommendation': bet_recommendation,
    }


# ====================
# Helper functions for backtesting and execution
# ====================

def _parse_int_draws(raw_lines):
    draws = []
    for line in raw_lines:
        if not line.strip(): continue
        parts = line.strip().split()
        if len(parts) < 5: continue
        try:
            d0 = int(parts[2]); d1 = int(parts[3]); d2 = int(parts[4])
            draws.append([d0, d1, d2])
        except ValueError: continue
    return draws


def _parse_records(raw_lines):
    records = []; seen = set()
    for line in raw_lines:
        if not line.strip(): continue
        parts = line.strip().split()
        if len(parts) < 5: continue
        issue = parts[0]
        if issue in seen: continue
        number = parts[2] + parts[3] + parts[4]
        records.append((issue, number))
        seen.add(issue)
    records.sort(key=lambda x: x[0])
    return records


def build_cpt_and_predict(int_draws, warmup=None):
    if warmup is None: warmup = CURRENT_PARAMS['warmup']
    cpt_data = _build_cpt(int_draws, warmup, CURRENT_PARAMS['fallback_threshold'])
    result = predict_6nums(int_draws, cpt_data, len(int_draws) - 1)
    return (cpt_data, result)


def predict_next_from_text_file(filepath, warmup=None):
    if warmup is None: warmup = CURRENT_PARAMS['warmup']
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    int_draws = _parse_int_draws(lines)
    if len(int_draws) < warmup + 10:
        raise ValueError("有效数据不足: 需要{}期，实际只有{}".format(warmup+10, len(int_draws)))
    records = _parse_records(lines)
    cpt_data = _build_cpt(int_draws, warmup, CURRENT_PARAMS['fallback_threshold'])
    result = predict_6nums(int_draws, cpt_data, len(int_draws) - 1)
    latest_issue = records[-1][0] if records else 'N/A'
    latest_number = ''.join(str(d) for d in records[-1][1]) if records else 'N/A'
    recent_results = [{'issue': issue, 'number': number} for issue, number in records[-30:]]
    return {
        'predicted_6': [str(d) for d in result['nums']],
        'scores': {str(d): round(v, 4) for d, v in result['scores'].items()},
        'ranked': result['ranked'],
        'confidence': result['confidence'],
        'calibrated_confidence': result['calibrated_confidence'],
        'success_score': result['success_score'],
        'sample_count': result['sample_count'],
        'entropy': result['entropy'],
        'entropy_level': result['entropy_level'],
        'blend_weight': result['blend_weight'],
        'consistency_score': result['consistency_score'],
        'consistency_level': result['consistency_level'],
        'overlap_score': result['overlap_score'],
        'signal_strength': result['signal_strength'],
        'zu_liu_rate': result['zu_liu_rate'],
        'zu_san_rate': result['zu_san_rate'],
        'bet_recommendation': result['bet_recommendation'],
        'recent_results': recent_results,
        'latest_issue': latest_issue,
        'latest_number': latest_number,
        'feature_details': result['features'],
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


def predict_for_backtest(draws_parsed, cpt_data, i):
    """Interface function compatible with backtest framework."""
    result = predict_6nums(draws_parsed, cpt_data, i)
    return {
        'nums': result['nums'],
        'scores': result['scores'],
        'ranked': result['ranked'],
        'confidence': result['calibrated_confidence'],
        'top6': result['top6'],
        'success_score': result['success_score'],
        'entropy': result['entropy'],
        'sample_count': result['sample_count'],
        'consistency_score': result['consistency_score'],
        'signal_strength': result['signal_strength'],
    }


if __name__ == '__main__':
    result = predict_next_from_text_file('pl3开奖历史.txt')
    print("v12 Enhanced Predictions:")
    print(f"  Predict 6-num: {result['predicted_6']}")
    print(f"  Raw Confidence: {result['confidence']:.4f}")
    print(f"  Calibrated Confidence: {result['calibrated_confidence']:.4f}")
    print(f"  Success Score: {result['success_score']:.4f}")
    print(f"  Sample count: {result['sample_count']}")
    print(f"  Entropy: {result['entropy']:.4f} ({result['entropy_level']})")
    print(f"  Blend weight: {result['blend_weight']:.3f}")
    print(f"  Consistency: {result['consistency_score']:.3f} ({result['consistency_level']})")
    print(f"  Overlap (top 5): {result['overlap_score']}/5")
    print(f"  Signal strength: {result['signal_strength']}")
    print(f"  Zu6 rate: {result['zu_liu_rate']:.2f}%")
    print(f"\\nRecommendation: {result['bet_recommendation']['action']} (Amount: {result['bet_recommendation']['amount']}元)")
    print(f"\\nPrediction summary:")
    print(f"  Issue: {result['latest_issue']} -> Next: {int(result['latest_issue'])+1}")
    print(f"  Latest number: {result['latest_number']}")