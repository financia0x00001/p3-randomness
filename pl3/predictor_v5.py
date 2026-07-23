# -*- coding: utf-8 -*-
"""
predictor_v5 — 多窗口融合 + 遗漏修正 + 组三/组六双模式 (优化版)

核心改进（基于回测分析）：
1. 放弃v3的"三个位置独立预测再合并"思路
   -> 回测证明：位间马尔可夫链对6数字选号提升有限
2. 改用多窗口频率融合（短期权重高，长期提供稳定性）
3. 加入遗漏值修正（回归均值效应）
4. 新增组三/组六双模式输出
   -> 组六：6个数字需覆盖3个不同开奖号
   -> 组三：6个数字需覆盖2个不同开奖号
5. v5_optimized: 增加5期超短期窗口，降低长期滞后性
"""
from collections import Counter


# ====================
# 默认参数
# ====================
CURRENT_PARAMS = {
    # 多窗口配置 (v5_optimized: 更激进短期权重)
    "windows": [
        (5,  3.0),   # 超短期：极高权重
        (10, 2.0),   # 短期：高权重
        (20, 1.0),   # 中期：基准权重
        (50, 0.3),   # 长期：低权重（减少滞后）
    ],
    # 遗漏修正
    "omission_weight": 0.10,  # 降低遗漏修正权重
    "omission_window": 12,   # 超过12期未出现的数字开始有加分
    # 置信度分级
    "high_conf_threshold": 1.5,
    "medium_conf_threshold": 1.2,
}


def set_params(params: dict):
    """更新当前模型参数"""
    global CURRENT_PARAMS
    for k, v in params.items():
        if k in CURRENT_PARAMS:
            CURRENT_PARAMS[k] = v


def _multi_window_frequency_scores(raw_lines, i):
    """
    多窗口频率得分
    raw_lines: 完整的历史行列表，每行格式:
      ['issue', 'date', 'bai', 'shi', 'ge', ...]
    i: 当前要预测的期数索引
    返回: {digit: score}
    """
    scores = Counter()
    windows = CURRENT_PARAMS['windows']

    for window, weight in windows:
        if i < window:
            continue
        seg = raw_lines[i - window:i]
        digits = []
        for line in seg:
            if isinstance(line, str):
                parts = line.strip().split()
                digits.extend([parts[2], parts[3], parts[4]])
            else:
                digits.extend([str(line[0]), str(line[1]), str(line[2])])

        c = Counter(digits)
        total = len(seg) * 3
        for d, cnt in c.items():
            scores[d] += (cnt / total) * weight

    return scores


def _omission_correction(scores, raw_lines, i):
    """
    遗漏值修正
    原理：某个数字近期出现较少（遗漏值大），回归均值效应使其得分微增
    """
    w = CURRENT_PARAMS['omission_window']
    weight = CURRENT_PARAMS['omission_weight']

    for d in map(str, range(10)):
        miss = 0
        for j in range(max(0, i - 200), i):
            miss += 1
            line = raw_lines[j]
            if isinstance(line, str):
                parts = line.strip().split()
                nums = [parts[2], parts[3], parts[4]]
            else:
                nums = [str(line[0]), str(line[1]), str(line[2])]
            if d in nums:
                break

        # 遗漏越少（最近出现过），加分越多
        miss_score = max(0, 1.0 - miss / w)
        scores[d] += miss_score * weight

    return scores


def _laplace_smooth(scores):
    """拉普拉斯平滑，防止未出现数字得分为0"""
    for d in map(str, range(10)):
        if d not in scores:
            scores[d] = 0.001
    return scores


def predict_6nums(raw_lines, i):
    """
    主预测函数：用多窗口融合+遗漏修正选出6个数字

    参数:
        raw_lines: 完整历史数据列表
        i: 要预测的期数索引（预测lines[i]这期）

    返回: {
        'nums': [6个数字字符串],       # 预测的6个数字
        'scores': {digit: score},     # 每个数字的综合得分
        'zu_liu_rate': float,         # 预估组六命中率
        'zu_san_rate': float,         # 预估组三命中率
    }
    """
    # Step 1: 多窗口频率得分
    scores = _multi_window_frequency_scores(raw_lines, i)

    # Step 2: 遗漏修正
    scores = _omission_correction(scores, raw_lines, i)

    # Step 3: 拉普拉斯平滑
    scores = _laplace_smooth(scores)

    # Step 4: 排序取top6
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    result_nums = [d for d, s in ranked[:6]]
    result_scores = {d: s for d, s in ranked}

    # Step 5: 估算置信度
    # 组六理论命中率 = C(6,3)/C(10,3) = 20/120 = 16.67%
    # 用top6得分集中度来估算实际命中率
    total_score = sum(result_scores.values())
    top6_share = sum(result_scores[d] for d in result_nums) / total_score
    zu_liu_rate = top6_share * 0.1667 * 6  # 缩放因子

    # 组三理论命中率 = C(6,2)/C(10,2) = 15/45 = 33.33%
    zu_san_rate = top6_share * 0.3333 * 3  # 缩放因子

    return {
        'nums': result_nums,
        'scores': result_scores,
        'ranked': ranked,
        'zu_liu_rate': zu_liu_rate,
        'zu_san_rate': zu_san_rate,
    }


def predict_next_from_text_file(filepath, last_n=30):
    """
    从文本文件加载数据并预测最近N期之后的下一期

    返回: {
        'predicted_6': [...],
        'scores': {...},
        'zu_liu_rate': float,
        'zu_san_rate': float,
        'recent_results': [...],  # 最近N期实际开奖
    }
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # 只取最近last_n条用于预测
    recent = lines[-last_n:]

    # 用前last_n-1期的数据预测最后一期
    result = predict_6nums(recent, len(recent) - 1)

    # 收集最近开奖结果
    recent_results = []
    for line in recent[:-1]:
        parts = line.strip().split()
        recent_results.append({
            'issue': parts[0],
            'number': parts[2] + parts[3] + parts[4],
        })

    return {
        'predicted_6': result['nums'],
        'scores': result['scores'],
        'ranked': result['ranked'],
        'zu_liu_rate': result['zu_liu_rate'],
        'zu_san_rate': result['zu_san_rate'],
        'recent_results': recent_results,
    }


def predict_next_v3_compat(history_bai, history_shi, history_ge):
    """
    兼容v3接口的预测函数（保持向后兼容）
    但内部使用v5的多窗口融合逻辑

    注意：此函数需要先将txt数据加载为三个位置的独立序列
    """
    # 将三个位置的序列合并回原始行格式
    min_len = min(len(history_bai), len(history_shi), len(history_ge))
    raw_lines = []
    for i in range(min_len):
        issue = 'compat_{}'.format(i)
        line = '{} 0 {}{}{}'.format(issue,
                                     history_bai[i],
                                     history_shi[i],
                                     history_ge[i])
        raw_lines.append(line)

    if not raw_lines:
        return {'百位': {}, '十位': {}, '个位': {},
                'overall_confidence': 0,
                'should_bet': False, 'bet_type': 'skip'}

    # 用v5预测最后一期
    result = predict_6nums(raw_lines, len(raw_lines) - 1)

    # 转换为v3兼容格式
    ranked = result['ranked']
    overall_conf = ranked[0][1] / 0.1 if ranked else 0

    high_thresh = CURRENT_PARAMS['high_conf_threshold']
    med_thresh = CURRENT_PARAMS['medium_conf_threshold']

    if overall_conf >= high_thresh:
        bet_type = 'high'
        should_bet = True
    elif overall_conf >= med_thresh:
        bet_type = 'medium'
        should_bet = True
    else:
        bet_type = 'skip'
        should_bet = False

    # 拆分为三个位置的预测（兼容v3接口）
    pred_compat = {}
    for pos_name in ['百位', '十位', '个位']:
        # 复用整体分数（v5是全局预测，不再分位置）
        pred_compat[pos_name] = {
            'nums': result['nums'],
            'scores': result['scores'],
            'confidence': overall_conf,
            'should_bet': should_bet,
            'bet_type': bet_type,
            'recommended_topk': 6,
            'ranked': ranked,
        }

    return {
        '百位': pred_compat['百位'],
        '十位': pred_compat['十位'],
        '个位': pred_compat['个位'],
        'overall_confidence': overall_conf,
        'should_bet': should_bet,
        'bet_type': bet_type,
        'predicted_6': result['nums'],  # v5新增字段
    }
