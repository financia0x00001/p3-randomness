# -*- coding: utf-8 -*-
"""
predictor_v11_v2 — v10 + 一致性增强版 2（优化版）

关键修正：
1. 移除位置奖励（会干扰原始排名）
2. 使用一致性分数作为质量过滤器而非简单加成
3. 当 CPT 和频率高度一致时，才给予高置信度评级
4. 在融合阶段引入动态调整：一致性越高，CPT 权重越高；一致性越低，更多依赖频率

回测目标：从 17.99% → >19.0%
"""
from collections import Counter, defaultdict
import math


# ====================
# 默认参数（v11_v2）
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
    "blend_alpha": 0.4,       # v7 频率基础权重
    "entropy_threshold": 0.08,
    # v11_v2 新增参数
    "consistency_min": 1.0,   # 最低一致性要求（低于此值视为信号弱）
    "consistency_boost": 0.15, # 一致性带来的融合权重增加
    "high_entropy_blend": 0.5, # 高熵时的最大融合权重
}


def set_params(params: dict):
    """更新当前模型参数"""
    global CURRENT_PARAMS
    for k, v in params.items():
        if k in CURRENT_PARAMS:
            CURRENT_PARAMS[k] = v


# ====================
# 工具函数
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


# ====================
# v7 频率打分
# ====================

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


# ====================
# BS CPT 部分
# ====================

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
# v11_v2: 一致性计算（核心改进）
# ====================

def compute_consistency_score(cpt_probs, freq_scores):
    """
    计算 CPT 与 v7 频率的一致性得分

    策略：两个源都排在前 k 位的数字，一致性高；只有单一来源支持的数字，一致性低
    Returns: (avg_consistency, top_consistent_digits)
    """
    # 获取各自的前5名
    cpt_ranked = sorted(cpt_probs.items(), key=lambda x: -x[1])
    cpt_top5 = set(d for d, _ in cpt_ranked[:5])

    freq_ranked = sorted(freq_scores.items(), key=lambda x: -x[1])
    freq_top5 = set(d for d, _ in freq_ranked[:5])

    # 计算每个数字的一致性
    consistency = {}
    for d in range(10):
        in_cpt = cpt_probs.get(d, 0)  # 用实际概率值代替二元标志
        in_freq = freq_scores.get(d, 0)

        # 如果两者都提供显著支持，则一致性好
        score = 0
        if in_cpt > 0.5 and in_freq > 0.5:
            score = 1.5  # 双重确认
        elif in_cpt > 0.5 or in_freq > 0.5:
            score = 1.0  # 单一支持
        else:
            score = 0.5  # 都不显著

        consistency[d] = score

    avg_cons = sum(consistency.values()) / 10.0
    # 找出一致性最高的几个数字
    top_cons = sorted([(d, s) for d, s in consistency.items()], key=lambda x: -x[1])[:3]
    top_cons_digits = set(d for d, _ in top_cons)

    return avg_cons, consistency, top_cons_digits


# ====================
# v11_v2: 自适应融合（带一致性过滤）
# ====================

def _adaptive_blend_v11_v2(cpt_probs, freq_scores, entropy):
    """
    v11_v2 自适应融合：基于熵和一致性的智能加权

    核心逻辑：
    - 高一致性 + 低熵 → 信任 CPT（保守策略）
    - 高一致性 + 高熵 → 平衡融合（策略性）
    - 低一致性 → 更多依赖 v7 频率（因为 CPT 不可靠）
    """
    base_alpha = CURRENT_PARAMS['blend_alpha']
    max_entropy = math.log2(10)

    # 计算一致性得分
    avg_cons, consistency, top_cons_digits = compute_consistency_score(cpt_probs, freq_scores)

    # 根据一致性调整融合策略
    if avg_cons >= 1.2:
        # 高一致性：CPT 可靠，可适当降低 v7 权重（除非熵很高）
        blended_alpha = base_alpha * 0.7
    elif avg_cons >= 0.8:
        # 中等一致性：平衡策略
        blended_alpha = base_alpha
    else:
        # 低一致性：CPT 不可靠，更多依赖 v7
        blended_alpha = base_alpha * 1.3

    # 根据熵值进一步调整（熵越高越均匀，越需依赖频率）
    blend_w = blended_alpha * (entropy / max_entropy)
    blend_w = max(0.05, min(blend_w, CURRENT_PARAMS['high_entropy_blend']))

    # 缩放频率到 CPT 的量级
    cpt_max = max(cpt_probs.values()) if cpt_probs else 1.0
    freq_max = max(freq_scores.values()) if freq_scores else 1.0

    scale_factor = cpt_max / freq_max if freq_max > 0 else 1.0
    scaled_freq = {d: freq_scores.get(d, 1.0) * scale_factor for d in range(10)}

    # 融合
    fused = {}
    for d in range(10):
        cp = cpt_probs.get(d, 0.1)
        sf = scaled_freq.get(d, 0.1)

        # 基础融合
        blended = cp * (1 - blend_w) + sf * blend_w

        # v11_v2 一致性奖励：对一致的数字额外加分
        cons_bonus = consistency.get(d, 0.5) * CURRENT_PARAMS['consistency_boost'] * 0.3
        blended += cons_bonus

        fused[d] = blended

    return fused, blend_w, consistency, avg_cons


# ====================
# 主预测函数（v11_v2）
# ====================

def predict_6nums_v11_v2(draws_parsed, cpt_data, i):
    """
    v11_v2 预测：BS CPT + v7 频率 + 一致性智能融合
    """
    # Step 1: CPT 预测
    cpt_result = _predict_from_cpt(cpt_data, draws_parsed, i)
    cpt_probs = cpt_result['probs']

    # Step 2: v7 频率
    freq_scores = _compute_freq_scores(draws_parsed, i)

    # Step 3: CPT 熵
    entropy = _compute_entropy(cpt_probs)

    # Step 4: v11_v2 智能融合
    fused, blend_w, consistency, avg_cons = _adaptive_blend_v11_v2(cpt_probs, freq_scores, entropy)

    # Step 5: 排序取 top-6
    ranked = sorted(fused.items(), key=lambda x: -x[1])
    top6_set = set(d for d, _ in ranked[:6])

    # 置信度：基于原始 CPT 概率和一致性校准
    raw_confidence = cpt_result['confidence']
    # 一致性校准：高一致性提升置信度，低一致性降低
    confidence_adjustment = 1.0 + (avg_cons - 1.0) * 0.2
    confidence = raw_confidence * confidence_adjustment

    # 计算融合率
    zu6_share = sum(fused.get(d, 0) for d in top6_set) / 10.0
    zu_liu_rate = zu6_share * 0.1667 * 6
    zu_san_rate = zu6_share * 0.3333 * 3

    return {
        'nums': [d for d, _ in ranked[:6]],
        'scores': fused,
        'ranked': [(str(d), round(v, 4)) for d, v in ranked],
        'confidence': confidence,
        'sample_count': cpt_result['sample_count'],
        'top6': top6_set,
        'cpt_probs': cpt_probs,
        'freq_scores': freq_scores,
        'entropy': entropy,
        'blend_weight': blend_w,
        'consistency_score': avg_cons,  # v11_v2 新增：输出一致性平均分
        'consistency_details': consistency,  # v11_v2 新增：各数字一致性评分
        'zu_liu_rate': zu_liu_rate,
        'zu_san_rate': zu_san_rate,
    }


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
    result = predict_6nums_v11_v2(int_draws, cpt_data, len(int_draws) - 1)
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
    result = predict_6nums_v11_v2(int_draws, cpt_data, len(int_draws) - 1)

    latest_issue = records[-1][0] if records else 'N/A'
    latest_number = records[-1][1] if records else 'N/A'

    recent_results = [
        {'issue': issue, 'number': number}
        for issue, number in records[-30:]
    ]

    return {
        'predicted_6': [str(d) for d in result['nums']],
        'scores': {str(d): round(v, 4) for d, v in result['scores'].items()},
        'ranked': [(str(d), round(v, 4)) for d, v in result['ranked']],
        'confidence': result['confidence'],
        'sample_count': result['sample_count'],
        'entropy': result['entropy'],
        'blend_weight': result['blend_weight'],
        'consistency_score': result['consistency_score'],  # v11_v2 新增
        'consistency_details': {str(d): round(v, 2) for d, v in result['consistency_details'].items()},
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
    print("v11_v2 Predictions:")
    print(f"  Predict 6-num: {result['predicted_6']}")
    print(f"  Confidence: {result['confidence']:.4f}")
    print(f"  Sample count: {result['sample_count']}")
    print(f"  Entropy: {result['entropy']:.4f}")
    print(f"  Blend weight: {result['blend_weight']:.3f}")
    print(f"  Consistency score: {result['consistency_score']:.3f}")
    print(f"  Zu6 rate: {result['zu_liu_rate']:.2f}%")
