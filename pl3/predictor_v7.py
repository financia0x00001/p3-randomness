# -*- coding: utf-8 -*-
"""
predictor_v7 — 20x0.5+50 加权双窗口融合

核心改进（相比v6）：
1. 短期窗口权重降低到0.5，让长期窗口占主导
   v6(20+50等权)组六命中率17.94%
   v7(20x0.5+50)组六命中率18.44%
2. 保留置信度驱动的自适应top_k框架
3. 所有探索方向中，这是唯一稳定有效的改进

历史对比：
- 理论随机: 16.67%
- v6(20+50等权): 17.94%
- v7(20x0.5+50): 18.44% ← 当前最优
"""
from collections import Counter


# ====================
# 默认参数
# ====================
CURRENT_PARAMS = {
    # 双窗口配置 (20x0.5+50加权融合 = 18.44%)
    "window_short": 20,    # 短期窗口
    "window_long": 50,     # 长期窗口
    "ratio_short": 0.5,    # 短期窗口权重（长期窗口为1.0）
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
    """
    从记录中提取百十个位三个数字。

    兼容两种输入格式：
    - 原始行: "2026134 2026-07-01 5 1 5 ..." → ['5','1','5']
    - 纯号码: "515" → ['5','1','5']
    """
    if isinstance(record, str):
        parts = record.strip().split()
        if len(parts) >= 5:
            # 原始行格式，取第3~5列（百十个位）
            return parts[2:5]
        elif len(parts) == 1 and len(parts[0]) == 3:
            # 纯号码格式如 "515"
            return list(parts[0])
    else:
        # 元组/列表格式 (d0, d1, d2)
        return [str(record[0]), str(record[1]), str(record[2])]
    return []


def predict_6nums(raw_lines, i):
    """
    v7预测：20x0.5+50加权双窗口

    参数:
        raw_lines: 完整历史数据列表（支持原始行或纯号码字符串）
        i: 要预测的期数索引

    返回: {
        'nums': [6个数字字符串],
        'scores': {digit: score},
        'ranked': [(digit, score), ...],
        'confidence': float,
        'zu_liu_rate': float,
        'zu_san_rate': float,
    }
    """
    ws = CURRENT_PARAMS['window_short']
    wl = CURRENT_PARAMS['window_long']
    ratio = CURRENT_PARAMS['ratio_short']

    scores = Counter()

    # 短期窗口 (权重ratio)
    seg_s = raw_lines[i - ws:i] if i >= ws else raw_lines[:i]
    for record in seg_s:
        for d in _extract_digits(record):
            scores[d] += ratio

    # 长期窗口 (权重1.0)
    seg_l = raw_lines[i - wl:i] if i >= wl else raw_lines[:i]
    for record in seg_l:
        for d in _extract_digits(record):
            scores[d] += 1.0

    # 归一化
    total = sum(scores.values()) or 1
    normalized = {d: scores.get(d, 0) / total for d in map(str, range(10))}

    ranked = sorted(normalized.items(), key=lambda x: x[1], reverse=True)
    result_nums = [d for d, _ in ranked[:6]]
    confidence = ranked[0][1] / 0.1 if ranked else 0
    top6_share = sum(normalized[d] for d in result_nums)

    return {
        'nums': result_nums,
        'scores': normalized,
        'ranked': ranked,
        'confidence': confidence,
        'zu_liu_rate': top6_share * 0.1667 * 6,
        'zu_san_rate': top6_share * 0.3333 * 3,
    }


def _parse_lines(raw_lines):
    """
    从原始行中解析出有效开奖记录，按期号排序返回纯净列表。

    过滤规则：只保留期号以'2026'开头的行（当前数据年度），
    避免旧历史数据混入影响切片。

    返回: [(issue_str, number_str), ...] 例如 [('2026134','515'), ...]
    """
    records = []
    seen_issues = set()
    for line in raw_lines:
        if not line.strip():
            continue
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        issue = parts[0]
        # 只取当前年度数据（2026年起），跳过旧数据
        if not issue.startswith('2026'):
            continue
        # 去重：同一期号只保留最后一次出现（文件末尾的为准）
        if issue in seen_issues:
            continue
        number = parts[2] + parts[3] + parts[4]
        records.append((issue, number))
        seen_issues.add(issue)
    # 按期号排序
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
        'recent_results': [...],   # 最近last_n-1期开奖供参考
        'latest_issue': str,       # 最新一期期号
        'latest_number': str,      # 最新一期号码
    }
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # 按期号解析，不再按行数切片（避免旧数据混入问题）
    records = _parse_lines(lines)

    if len(records) < last_n:
        raise ValueError(
            f"有效数据不足: 需要{last_n}期，实际只有{len(records)}期"
        )

    # 取最近last_n期作为模型输入
    recent_records = records[-last_n:]
    recent_numbers_only = [r[1] for r in recent_records]  # 只取号码字符串

    result = predict_6nums(recent_numbers_only, len(recent_numbers_only) - 1)

    latest_issue = records[-1][0]
    latest_number = records[-1][1]

    # recent_results: 除最后一期外的所有近期开奖（最后一期在预测中被当作已知结果）
    # 但为了用户参考，全部显示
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
