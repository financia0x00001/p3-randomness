# predictor_v3 — 最终版：简单有效 + 置信度分级 + 选择性投注
from collections import Counter
import math

# =====================
# 默认参数
# =====================
CURRENT_PARAMS = {
    # 基础频率
    "recent_window": 50,      # 近期回溯窗口
    "long_window": 300,       # 长期回溯窗口
    # 马尔可夫
    "markov_weight": 0.2,     # 马尔可夫得分的权重（不高估）
    # 置信度分级
    "high_conf_threshold": 1.5,   # 高置信阈值（相对均匀基准的倍数）
    "medium_conf_threshold": 1.2, # 中置信阈值
    "adaptive_topk": True,        # 是否自适应调整top_k
    # 和值偏好
    "sum_range_low": 6,
    "sum_range_high": 23,
}


def set_params(params: dict):
    """更新当前模型参数"""
    global CURRENT_PARAMS
    for k, v in params.items():
        if k in CURRENT_PARAMS:
            CURRENT_PARAMS[k] = v


def _build_markov_scores(history):
    """
    构建马尔可夫转移得分
    返回: {digit: score}
    """
    if len(history) < 10:
        return {str(i): 0.1 for i in range(10)}

    # 拉普拉斯平滑的转移矩阵
    count = [[0]*10 for _ in range(10)]
    total = [0]*10

    for i in range(len(history)-1):
        curr = int(history[i])
        nxt = int(history[i+1])
        count[curr][nxt] += 1
        total[curr] += 1

    smooth = 1.0
    last_digit = int(history[-1])
    scores = {}
    for d in range(10):
        scores[str(d)] = (count[last_digit][d] + smooth) / (total[last_digit] + 10 * smooth)

    return scores


def _frequency_scores(history, window):
    """计算指定窗口的频率得分"""
    seg = history[-window:] if len(history) >= window else history
    counts = Counter(seg)
    smooth = 1
    scores = {}
    for d in range(10):
        scores[str(d)] = (counts.get(str(d), 0) + smooth) / (len(seg) + 10 * smooth)
    return scores


def predict_model(history, pos='百', top_k=None):
    """
    改进版预测模型 v3：
    1. 双段频率统计（近期+长期）
    2. 轻权重马尔可夫链
    3. 置信度评分
    4. 自适应top_k

    返回: {
        'nums': [...],          # 预测数字列表
        'scores': {...},        # 每个数字的得分
        'confidence': float,    # 置信度 (0-2+)
        'should_bet': bool,     # 是否应该投注
        'bet_type': str,        # 'high'/'medium'/'skip'
        'recommended_topk': int # 推荐的top_k
    }
    """
    params = CURRENT_PARAMS

    if top_k is None:
        top_k = params.get('recent_window', 50) // 10  # 默认5

    if not history:
        return {'nums': [], 'scores': {}, 'confidence': 0,
                'should_bet': False, 'bet_type': 'skip', 'recommended_topk': top_k}

    # --- Step 1: 频率得分 ---
    freq_recent = _frequency_scores(history, params['recent_window'])
    freq_long = _frequency_scores(history, params['long_window'])

    # 融合：近期权重略高
    base_scores = {}
    for d in map(str, range(10)):
        base_scores[d] = 0.6 * freq_recent[d] + 0.4 * freq_long[d]

    # --- Step 2: 马尔可夫得分（轻权重） ---
    markov_scores = _build_markov_scores(history)
    mw = params['markov_weight']
    for d in base_scores:
        base_scores[d] = (1 - mw) * base_scores[d] + mw * markov_scores[d]

    # --- Step 3: 和值偏好微调 ---
    mid = 13.5
    std = 5.0
    expected_per_pos = mid / 3.0
    sum_weight = 0.1

    for d in map(str, range(10)):
        digit_val = int(d)
        deviation = abs(digit_val - expected_per_pos) / std
        factor = 1.0 + sum_weight * math.exp(-deviation ** 2 / 2) - sum_weight * 0.5
        base_scores[d] *= factor

    # --- Step 4: 排序取 top_k ---
    ranked = sorted(base_scores.items(), key=lambda x: x[1], reverse=True)
    result_nums = [x[0] for x in ranked[:top_k]]
    result_scores = {d: s for d, s in ranked}

    # --- Step 5: 计算置信度 ---
    # 置信度 = top1得分 / 均匀分布基准(0.1)
    top_score = result_nums[0] and result_scores[result_nums[0]] or 0
    confidence = top_score / 0.1

    # --- Step 6: 判断投注类型 ---
    high_thresh = params['high_conf_threshold']
    med_thresh = params['medium_conf_threshold']

    if confidence >= high_thresh:
        bet_type = 'high'
        should_bet = True
    elif confidence >= med_thresh:
        bet_type = 'medium'
        should_bet = True
    else:
        bet_type = 'skip'
        should_bet = False

    # --- Step 7: 自适应top_k ---
    if params.get('adaptive_topk', True):
        if confidence >= 1.5:
            recommended_topk = 4  # 高置信，少买精
        elif confidence >= 1.2:
            recommended_topk = 6  # 中置信，常规
        else:
            recommended_topk = 8  # 低置信，多买防守
    else:
        recommended_topk = top_k

    # 打印位评分排行
    print(f"[PREDICT] {pos} 位评分排行: {ranked[:10]}")
    print(f"   [CONF] 置信度: {confidence:.2f} ({bet_type})")
    print(f"   [BET] 是否投注: {'是' if should_bet else '否'}")
    print(f"   [TOPK] 推荐top_k: {recommended_topk}")

    return {
        'nums': result_nums,
        'scores': result_scores,
        'confidence': confidence,
        'should_bet': should_bet,
        'bet_type': bet_type,
        'recommended_topk': recommended_topk,
        'ranked': ranked,
    }


def predict_next(history_bai, history_shi, history_ge):
    """
    使用改进模型预测下一期的三个位置
    返回: {
        '百位': {...}, '十位': {...}, '个位': {...},
        'overall_confidence': ...,
        'should_bet': bool,
        'bet_type': str
    }
    """
    pred_bai = predict_model(history_bai, pos='百')
    pred_shi = predict_model(history_shi, pos='十')
    pred_ge = predict_model(history_ge, pos='个')

    confs = [pred_bai['confidence'], pred_shi['confidence'], pred_ge['confidence']]
    overall_confidence = max(confs)

    # 综合是否投注：至少两位高置信度才投注
    high_count = sum(1 for c in confs if c >= CURRENT_PARAMS['high_conf_threshold'])
    medium_count = sum(1 for c in confs if c >= CURRENT_PARAMS['medium_conf_threshold'])

    if high_count >= 2:
        bet_type = 'high'
        should_bet = True
    elif medium_count >= 2:
        bet_type = 'medium'
        should_bet = True
    else:
        bet_type = 'skip'
        should_bet = False

    return {
        '百位': pred_bai,
        '十位': pred_shi,
        '个位': pred_ge,
        'overall_confidence': overall_confidence,
        'should_bet': should_bet,
        'bet_type': bet_type,
    }
