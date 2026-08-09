# -*- coding: utf-8 -*-
"""
predictor_oe.py — OE CPT 模型（Odd/Even Pattern 条件概率表）

核心思路：与 BS CPT 完全对称，但用 Parity (奇偶) 替代 Big/Small。

BS: 每个数字 >=5 为 Big (True), <5 为 Small (False)
OE: 每个数字 %2==1 为 Odd (True), %2==0 为 Even (False)

两者都是 8 种模式，信号正交，如果 BS CPT 有信号，OE CPT 也可能有独立信号。

架构（与 predictor_v9 完全一致）：
- 双期 OE 模式作为主条件，单期作为 fallback
- 样本阈值 < 10 时自动回退到单期模式
- 累积构建 CPT（不是滑动窗口）
"""
from collections import Counter, defaultdict


CURRENT_PARAMS = {
    "warmup": 1000,
    "fallback_threshold": 10,
}


def set_params(params: dict):
    global CURRENT_PARAMS
    for k, v in params.items():
        if k in CURRENT_PARAMS:
            CURRENT_PARAMS[k] = v


def _oe_pat(d):
    """将单个开奖的三个数字转换为 Odd/Even 模式"""
    return tuple(x % 2 for x in d)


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


def _build_cpt(draws, warmup, fb_thresh):
    """
    构建双期 OE CPT + 单期 fallback CPT

    Args:
        draws: list of [int, int, int]
        warmup: 使用多少期数据构建CPT
        fb_thresh: fallback阈值

    Returns:
        (cpt2, tot2, cpt1, tot1)
    """
    cpt2 = defaultdict(lambda: Counter())
    tot2 = Counter()
    cpt1 = defaultdict(lambda: Counter())
    tot1 = Counter()

    end = min(warmup, len(draws) - 1)
    for j in range(end - 1):
        prev = _oe_pat(draws[j-1]) if j > 0 else _oe_pat(draws[0])
        curr = _oe_pat(draws[j])

        key = (prev, curr)
        for d in draws[j+1]:
            cpt2[key][d] += 1
        tot2[key] += 3

        for d in draws[j+1]:
            cpt1[curr][d] += 1
        tot1[curr] += 3

    return (cpt2, tot2, cpt1, tot1)


def _predict_from_cpt(cpt_data, draws, i):
    """
    从 CPT 获取 top-6 预测

    Args:
        cpt_data: (cpt2, tot2, cpt1, tot1)
        draws: 解析后的开奖列表
        i: 当前期索引（用 draws[i] 的条件预测下一期）
    """
    cpt2, tot2, cpt1, tot1 = cpt_data
    fb = CURRENT_PARAMS['fallback_threshold']

    prev = _oe_pat(draws[i-1]) if i > 0 else _oe_pat(draws[0])
    curr = _oe_pat(draws[i])

    key = (prev, curr)
    cnt = tot2.get(key, 0)

    if cnt < fb:
        # 双期样本不足，回退到单期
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


def predict_6nums(draws_parsed, cpt_data, i):
    """
    预测下一期的 top-6 数字

    Returns:
        { 'nums': [6个数字], 'scores': {digit: prob}, 'ranked': [...],
          'confidence': float, 'sample_count': int }
    """
    result = _predict_from_cpt(cpt_data, draws_parsed, i)
    return {
        'nums': result['nums'],
        'scores': result['probs'],
        'ranked': result['ranked'],
        'confidence': result['confidence'],
        'sample_count': result['sample_count'],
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


def predict_next_from_text_file(filepath, warmup=None):
    if warmup is None:
        warmup = CURRENT_PARAMS['warmup']

    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    int_draws = _parse_int_draws(lines)
    if len(int_draws) < warmup + 10:
        raise ValueError(
            f"有效数据不足: 需要{warmup+10}期，实际只有{len(int_draws)}期"
        )

    records = _parse_records(lines)
    cpt_data = _build_cpt(int_draws, warmup, CURRENT_PARAMS['fallback_threshold'])
    result = _predict_from_cpt(cpt_data, int_draws, len(int_draws) - 1)

    latest_issue = records[-1][0] if records else 'N/A'
    latest_number = records[-1][1] if records else 'N/A'

    recent_results = [
        {'issue': issue, 'number': number}
        for issue, number in records[-30:]
    ]

    return {
        'predicted_6': [str(d) for d in result['nums']],
        'scores': {str(d): round(v, 4) for d, v in result['probs'].items()},
        'ranked': [(str(d), round(v, 4)) for d, v in result['ranked']],
        'confidence': result['confidence'],
        'sample_count': result['sample_count'],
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