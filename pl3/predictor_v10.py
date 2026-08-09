# -*- coding: utf-8 -*-
"""
predictor_v10 — v9 + v7频率融合模型（方案A）

核心思路：
当BS CPT概率分布均匀时（区分度低），用v7频率做tiebreaker。
当CPT信号强时（区分度高），以CPT为主。

具体实现：
1. 保留v9的BS CPT作为主预测器
2. 同时计算v7双窗口频率分数
3. 根据CPT的"熵值"决定融合权重：
   - CPT均匀（高熵）→ 更多依赖v7
   - CPT集中（低熵）→ 更多依赖CPT

回测基线：
- v7: 18.02%
- v9 (纯CPT): 19.55%
- v10 (融合): 目标 > 19.55%
- warmup=1000 融合: ~19.6% (默认 warmup 已从300改为1000)
"""
from collections import Counter, defaultdict
import math


# ====================
# 默认参数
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
    """将单个开奖的三个数字转换为Big/Small模式"""
    return tuple(x >= 5 for x in d)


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


# ====================
# v7 频率打分部分
# ====================

def _compute_freq_scores(draws, i):
    """
    计算v7频率分数

    Returns:
        normalized: {digit: score} 归一化后的频率分数
    """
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
# BS CPT部分
# ====================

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
    """计算概率分布的熵（越高越均匀）

    probs: {digit: value} 其中values总和不一定为1
    先标准化为概率分布再计算香农熵
    """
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
# 融合预测（方案A核心）
# ====================

def _adaptive_blend(cpt_probs, freq_scores, entropy):
    """
    自适应融合CPT概率和v7频率分数

    策略：
    - CPT熵越低（信号越集中）→ 更多信任CPT
    - CPT熵越高（信号越均匀）→ 更多信任v7频率

    Args:
        cpt_probs: {digit: probability} from BS CPT (范围约0-4)
        freq_scores: {digit: frequency_score} from v7 (范围约0.5-2.0)
        entropy: CPT分布的香农熵 (0=完全集中, log2(10)≈3.32=完全均匀)

    Returns:
        fused: {digit: blended_score}
    """
    base_alpha = CURRENT_PARAMS['blend_alpha']  # 基础v7权重
    max_entropy = math.log2(10)  # 最大可能熵 ≈ 3.32

    # 根据熵值动态调整融合权重
    blend_w = base_alpha * (entropy / max_entropy)
    blend_w = max(0.05, min(blend_w, 0.6))

    # 关键：将freq_scores缩放到与cpt_probs同一量级
    # CPT概率总和≈10，v7频率总和也≈10（归一化后），直接加权即可
    # 但v7的值域太小，需要放大
    cpt_max = max(cpt_probs.values()) if cpt_probs else 1.0
    freq_max = max(freq_scores.values()) if freq_scores else 1.0

    # 缩放v7频率到CPT的量级
    scale_factor = cpt_max / freq_max if freq_max > 0 else 1.0
    scaled_freq = {d: freq_scores.get(d, 1.0) * scale_factor for d in range(10)}

    fused = {}
    for d in range(10):
        cp = cpt_probs.get(d, 0.1)
        sf = scaled_freq.get(d, 0.1)
        # 加权融合
        fused[d] = cp * (1 - blend_w) + sf * blend_w

    return fused


def predict_6nums(draws_parsed, cpt_data, i):
    """
    v10预测：BS CPT + v7频率自适应融合

    Args:
        draws_parsed: 解析后的开奖列表 [[int,int,int], ...]
        cpt_data: 预构建的CPT数据
        i: 要预测的期索引

    Returns:
        {
            'nums': [6个数字],
            'scores': {digit: fused_score},
            'ranked': [(digit, score), ...],
            'confidence': float,
            'sample_count': int,
            'cpt_probs': {digit: prob},  # 原始CPT概率
            'freq_scores': {digit: score},  # v7频率分数
            'entropy': float,  # CPT熵
            'blend_weight': float,  # 实际使用的融合权重
        }
    """
    # Step 1: 获取CPT预测
    cpt_result = _predict_from_cpt(cpt_data, draws_parsed, i)
    cpt_probs = cpt_result['probs']

    # Step 2: 获取v7频率分数
    freq_scores = _compute_freq_scores(draws_parsed, i)

    # Step 3: 计算CPT熵
    entropy = _compute_entropy(cpt_probs)

    # Step 4: 自适应融合
    fused = _adaptive_blend(cpt_probs, freq_scores, entropy)

    # Step 5: 排序取top-6
    ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
    top6 = set(d for d, _ in ranked[:6])

    # 置信度：融合后top数字的概率
    confidence = ranked[0][1]

    # 计算实际融合权重（用于调试）
    base_alpha = CURRENT_PARAMS['blend_alpha']
    max_entropy = math.log2(10)
    blend_w = base_alpha * (entropy / max_entropy)
    blend_w = max(0.05, min(blend_w, 0.6))

    zu6_share = sum(fused.get(d, 0) for d in top6) / 10.0
    zu_liu_rate = zu6_share * 0.1667 * 6
    zu_san_rate = zu6_share * 0.3333 * 3

    return {
        'nums': [d for d, _ in ranked[:6]],
        'scores': fused,
        'ranked': ranked,
        'confidence': confidence,
        'sample_count': cpt_result['sample_count'],
        'top6': top6,
        'cpt_probs': cpt_probs,
        'freq_scores': freq_scores,
        'entropy': entropy,
        'blend_weight': blend_w,
        'zu_liu_rate': zu_liu_rate,
        'zu_san_rate': zu_san_rate,
    }


def _parse_int_draws(raw_lines):
    """从原始行中解析出有效开奖记录为整数列表"""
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
    """从原始行中解析出带期号的记录列表（用于输出展示）"""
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
    """
    构建CPT并预测最后一期（供回测使用）

    Returns:
        (cpt_data, prediction_dict)
    """
    if warmup is None:
        warmup = CURRENT_PARAMS['warmup']

    cpt_data = _build_cpt(int_draws, warmup, CURRENT_PARAMS['fallback_threshold'])
    result = predict_6nums(int_draws, cpt_data, len(int_draws) - 1)
    return (cpt_data, result)


def predict_next_from_text_file(filepath, warmup=None):
    """
    从文本文件加载数据并预测下一期
    """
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
    result = predict_6nums(int_draws, cpt_data, len(int_draws) - 1)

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
        'zu_liu_rate': result['zu_liu_rate'],
        'zu_san_rate': result['zu_san_rate'],
        'recent_results': recent_results,
        'latest_issue': latest_issue,
        'latest_number': latest_number,
    }


def classify_type(digits):
    """判断开奖类型"""
    c = Counter(str(d) for d in digits)
    counts = sorted(c.values(), reverse=True)
    if counts[0] == 3:
        return 'baozi'
    elif counts[0] == 2:
        return 'zu3'
    else:
        return 'zu6'
