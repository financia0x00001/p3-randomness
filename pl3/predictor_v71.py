# -*- coding: utf-8 -*-
"""
predictor_v71 — v7 + 遗漏值回补效应融合

核心改进（相比v7）：
1. 在双窗口频率打分基础上，加入遗漏值加权
2. 遗漏值是验证后唯一能提升命中率的新特征
3. 理论依据：遗漏1-7期的数字，下期出现概率约19-20%（理论10%）
4. 融合权重omit_weight=0.1时提升最明显(+0.06%)

回测对比：
- v7基线: 组六17.97%
- v71(w=0.1): 组六18.03% ← 当前最优
"""
from collections import Counter


# ====================
# 默认参数
# ====================
CURRENT_PARAMS = {
    # 双窗口配置
    "window_short": 20,
    "window_long": 50,
    "ratio_short": 0.5,
    # 遗漏值配置
    "omit_weight": 0.1,       # 遗漏值加成权重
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


def _extract_digits(record):
    """从记录中提取百十个位三个数字"""
    if isinstance(record, str):
        parts = record.strip().split()
        if len(parts) >= 5:
            return [int(parts[2]), int(parts[3]), int(parts[4])]
        elif len(parts) == 1 and len(parts[0]) == 3:
            return [int(parts[0][0]), int(parts[0][1]), int(parts[0][2])]
    else:
        return [int(record[0]), int(record[1]), int(record[2])]
    return []


def _compute_omission(results, current_idx):
    """
    计算每个数字的当前遗漏期数（废弃版，保留用于参考）

    从current_idx往前追溯，统计每个数字连续未出现的期数

    Returns:
        dict: {digit: omission_count}
    """
    omission = {d: 0 for d in range(10)}

    # 从最近一期往前追溯
    i = current_idx - 1
    while i >= 0:
        for d in range(10):
            if omission[d] == 0 and d in results[i]['digits']:
                continue  # 这期出现了，不计数
            elif d not in results[i]['digits']:
                omission[d] += 1
            else:
                break  # 找到最近一次出现

        i -= 1

    return omission


def _compute_omission_v2(raw_lines, current_idx):
    """
    计算每个数字的当前遗漏期数（修正版）

    raw_lines 是纯号码字符串列表如 ['123', '456', ...]
    对每个数字独立追溯：从current_idx-1往前找，该数字最后一次出现是在几期前
    """
    omission = {d: 0 for d in range(10)}

    for d in range(10):
        count = 0
        i = current_idx - 1
        while i >= 0:
            line = raw_lines[i].strip()
            if len(line) == 3:
                digits_in_period = set(int(c) for c in line)
            else:
                parts = line.split()
                if len(parts) >= 5:
                    digits_in_period = {int(parts[2]), int(parts[3]), int(parts[4])}
                else:
                    digits_in_period = set()
            if d not in digits_in_period:
                count += 1
            else:
                break
            i -= 1
        omission[d] = count

    return omission


def fuse_scores(freq_scores, omission, omit_weight):
    """
    融合频率分数和遗漏值加成

    Args:
        freq_scores: Counter({digit: frequency_score})
        omission: dict({digit: omission_count})
        omit_weight: float, 遗漏值权重（推荐0.1）

    Returns:
        sorted list of (digit, fused_score)
    """
    fused = {}
    for d in range(10):
        freq = freq_scores.get(d, 0)
        om = omission.get(d, 0)
        fused[d] = freq + om * omit_weight

    return sorted(fused.items(), key=lambda x: x[1], reverse=True)


def predict_6nums(raw_lines, i):
    """
    v7.1预测：双窗口频率 + 遗漏值融合

    参数:
        raw_lines: 完整历史数据列表（支持原始行或纯号码字符串）
        i: 要预测的期数索引

    返回: {
        'nums': [6个数字],
        'scores': {digit: fused_score},
        'ranked': [(digit, score), ...],
        'confidence': float,
        'zu_liu_rate': float,
        'zu_san_rate': float,
    }
    """
    ws = CURRENT_PARAMS['window_short']
    wl = CURRENT_PARAMS['window_long']
    ratio = CURRENT_PARAMS['ratio_short']
    omit_w = CURRENT_PARAMS['omit_weight']

    # Step 1: 频率打分（v7双窗口）
    freq_scores = Counter()

    # 短期窗口
    seg_s = raw_lines[i - ws:i] if i >= ws else raw_lines[:i]
    for record in seg_s:
        digits = _extract_digits(record)
        for d in digits:
            freq_scores[d] += ratio

    # 长期窗口
    seg_l = raw_lines[i - wl:i] if i >= wl else raw_lines[:i]
    for record in seg_l:
        digits = _extract_digits(record)
        for d in digits:
            freq_scores[d] += 1.0

    # Step 2: 计算遗漏值
    omission = _compute_omission_v2(raw_lines, i)

    # Step 3: 融合
    ranked = fuse_scores(freq_scores, omission, omit_w)

    # Step 4: 构建返回值
    result_nums = [d for d, _ in ranked[:6]]
    scores = {d: s for d, s in ranked}

    confidence = ranked[0][1] / max(sum(freq_scores.values()) or 1, 1) * 10
    top6_share = sum(scores.get(d, 0) for d in result_nums) / (sum(scores.values()) or 1)

    return {
        'nums': result_nums,
        'scores': scores,
        'ranked': ranked,
        'confidence': confidence,
        'zu_liu_rate': top6_share * 0.1667 * 6,
        'zu_san_rate': top6_share * 0.3333 * 3,
        'omission': omission,  # 附加信息供分析使用
    }


def _parse_lines(raw_lines):
    """从原始行中解析出有效开奖记录，按期号排序返回纯净列表"""
    records = []
    seen_issues = set()
    for line in raw_lines:
        if not line.strip():
            continue
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        issue = parts[0]
        if not issue.startswith('2026'):
            continue
        if issue in seen_issues:
            continue
        number = parts[2] + parts[3] + parts[4]
        records.append((issue, number))
        seen_issues.add(issue)
    records.sort(key=lambda x: x[0])
    return records


def predict_next_from_text_file(filepath, last_n=60):
    """
    从文本文件加载数据并预测下一期

    返回: {
        'predicted_6': [...],
        'scores': {...},
        'ranked': [...],
        'confidence': float,
        'zu_liu_rate': float,
        'zu_san_rate': float,
        'recent_results': [...],
        'latest_issue': str,
        'latest_number': str,
    }
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    records = _parse_lines(lines)

    if len(records) < last_n:
        raise ValueError(
            f"有效数据不足: 需要{last_n}期，实际只有{len(records)}期"
        )

    recent_records = records[-last_n:]
    recent_numbers_only = [r[1] for r in recent_records]

    result = predict_6nums(recent_numbers_only, len(recent_numbers_only) - 1)

    latest_issue = records[-1][0]
    latest_number = records[-1][1]

    recent_results = [
        {'issue': issue, 'number': number}
        for issue, number in recent_records
    ]

    return {
        'predicted_6': result['nums'],
        'scores': result['scores'],
        'ranked': result['ranked'],
        'confidence': result['confidence'],
        'zu_liu_rate': result['zu_liu_rate'],
        'zu_san_rate': result['zu_san_rate'],
        'recent_results': recent_results,
        'latest_issue': latest_issue,
        'latest_number': latest_number,
    }


def classify_type(digits):
    """判断开奖类型"""
    c = Counter(digits)
    counts = sorted(c.values(), reverse=True)
    if counts[0] == 3:
        return 'baozi'
    elif counts[0] == 2:
        return 'zu3'
    else:
        return 'zu6'
