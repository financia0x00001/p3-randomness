# -*- coding: utf-8 -*-
"""
predictor_v13_1 — v13.1 增强版（多维度加权评分模型）

设计理念：
基于 v10/v11 核心算法，全面整合 s.txt 提出的统计分析框架：
1. 数据预处理与周期划分（30期切片）
2. 三位独立形态分析（奇偶/大小/01路偏差）
3. 遗漏值补偿机制（冷号反弹指标）
4. 和值与跨度收敛预测
5. 胆拖推荐池生成（独胆3个 + 组6码5码复式）

回测基线继承自v10：~19.0%组六命中率（目标提升1-2个百分点）

版本特性：
1. 保留 v10 的自适应融合策略作为基础预测层
2. 增加位置特异性特征（百/十/个分别建模）
3. 引入冷热周期回归分析的维度加权
4. 实现遗漏值"超跌反弹"评估
5. 和值正态拟合 + 移动平均中心区间预测
6. 输出符合s.txt要求的完整分析报告格式
"""

from collections import Counter, defaultdict
import math
import json
from typing import Dict, List, Tuple, Optional


# ====================
# 默认参数配置
# ====================
CURRENT_PARAMS = {
    # ===== BS CPT 配置（同v10） =====
    "warmup": 1000,
    "fallback_threshold": 10,

    # ===== v7 频率配置（同v10） =====
    "window_short": 20,
    "window_long": 50,
    "ratio_short": 0.5,

    # ===== 融合配置（同v10） =====
    "blend_alpha": 0.4,       # v7频率权重
    "entropy_threshold": 0.08,

    # ===== v13.1 新增参数 =====
    "cycle_length": 30,       # 周期长度（期数）
    "weight_recent": 0.6,     # 近10期权重
    "weight_short": 0.3,      # 近30期权重
    "weight_all": 0.1,        # 全历史权重

    # 形态分析相关
    "parity_deviation_threshold": 1.5,   # 奇偶偏差显著阈值
    "size_deviation_threshold": 1.5,     # 大小偏差显著阈值
    "path012_deviation_threshold": 1.5,  # 012路偏差显著阈值

    # 遗漏值补偿
    "omission_threshold_factor": 2.0,    # 超遗漏倍数触发补偿

    # 和值预测
    "sum_window_ma": 10,                # 和值移动平均窗口
    "sum_regression_window": 60,        # 和值正态拟合窗口

    # 胆拖生成
    "dan_count": 3,                     # 独胆数量
    "code_set_size": 5                  # 组选6码个数
}


def set_params(params: dict):
    """更新当前模型参数"""
    global CURRENT_PARAMS
    for k, v in params.items():
        if k in CURRENT_PARAMS:
            CURRENT_PARAMS[k] = v


# ====================
# 工具函数（兼容v10/v11）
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


# ====================
# v7 频率打分部分（位置感知增强）
# ====================

def _compute_position_freq_scores(draws, i, cycle_length: int = 30):
    """
    计算各位置的频率分数（位置独立统计）

    Returns:
        {
            'bai': {digit: score},
            'shi': {digit: score},
            'ge': {digit: score},
            'total': {digit: score}  # 总和频率
        }
    """
    ws = CURRENT_PARAMS['window_short']
    wl = CURRENT_PARAMS['window_long']
    ratio = CURRENT_PARAMS['ratio_short']

    scores_bai = Counter()
    scores_shi = Counter()
    scores_ge = Counter()
    scores_total = Counter()

    seg_s = draws[i - ws:i] if i >= ws else draws[:i]
    seg_l = draws[i - wl:i] if i >= wl else draws[:i]

    for rec in seg_s:
        scores_bai[rec[0]] += ratio * 0.33
        scores_shi[rec[1]] += ratio * 0.33
        scores_ge[rec[2]] += ratio * 0.33
        scores_total.update(rec)

    for rec in seg_l:
        scores_bai[rec[0]] += 1.0 * 0.33
        scores_shi[rec[1]] += 1.0 * 0.33
        scores_ge[rec[2]] += 1.0 * 0.33
        scores_total.update(rec)

    def normalize(counter):
        total = sum(counter.values()) or 1
        return {d: counter.get(d, 0) / total * 10 for d in range(10)}

    return {
        'bai': normalize(scores_bai),
        'shi': normalize(scores_shi),
        'ge': normalize(scores_ge),
        'total': normalize(scores_total),
    }


# ====================
# 周期分析与多维热度计算
# ====================

def _build_cyclic_analysis(draws, cycle_length: int = 30):
    """
    构建周期性分析数据

    Returns:
        {
            'cycles': List[List[List[int]]],          # 每期的分组
            'warmup_data': List[List[int]],           # warmup之前的数据
            'current_cycle_idx': int                  # 当前所在周期索引
        }
    """
    n = len(draws)
    # 按cycle_length切分周期
    cycles = []
    for j in range(0, n, cycle_length):
        cycle = draws[j:j + cycle_length]
        cycles.append(cycle)

    warmup_start = max(0, len(cycles) - 5)  # 最近5个周期为活跃分析区
    warmup_data = []
    for c in cycles[warmup_start:]:
        warmup_data.extend(c)

    current_cycle_idx = min(len(cycles) - 1, (n - 1) // cycle_length)

    return {
        'cycles': cycles,
        'warmup_data': warmup_data,
        'current_cycle_idx': current_cycle_idx,
    }


def _compute_multi_scale_weights(draws, i, weights=None):
    """
    计算多尺度权重（近期偏好策略）
    返回各数字在三个时间维度的加权得分

    weights: {'recent': 0.6, 'short': 0.3, 'all': 0.1}
    """
    if weights is None:
        weights = {
            'recent': CURRENT_PARAMS['weight_recent'],
            'short': CURRENT_PARAMS['weight_short'],
            'all': CURRENT_PARAMS['weight_all'],
        }

    recent_end = max(0, i - CURRENT_PARAMS['window_short'])  # 近30期
    short_end = max(0, i - CURRENT_PARAMS['window_long'])    # 近50期

    # 近10期（近期权重0.6）
    scores = Counter()
    recent_seg = draws[max(0, i - 10):i]
    for rec in recent_seg:
        for d in rec:
            scores[d] += weights['recent'] * 1.0 / 10  # 归一化到总权重0.6

    # 近30期（短期权重0.3）— 排除近期已覆盖的
    mid_seg = draws[recent_end:i] if recent_end < i else []
    for rec in mid_seg:
        for d in rec:
            scores[d] += weights['short'] * 1.0 / 30  # 归一化到总权重0.3

    # 全部历史（长期权重0.1）
    all_seg = draws[:short_end] if short_end > 0 else []
    for rec in all_seg:
        for d in rec:
            scores[d] += weights['all'] * 1.0 / (len(all_seg) * 3)  # 归一化

    # 归一化到10分制
    total = sum(scores.values()) or 1
    normalized = {d: scores[d] / total * 10 for d in range(10)}
    return normalized


# ====================
# 位置形态分析（奇偶/大小/012路）
# ====================

def _parity_pattern(d):
    """返回奇偶标记：0=偶，1=奇"""
    return d % 2


def _size_pattern(d):
    """返回大小标记：0=小(0-4)，1=大(5-9)"""
    return 0 if d < 5 else 1


def _path012_pattern(d):
    """返回012路标记：除3余数"""
    return d % 3


def _position_statistics(draws, positions: List[int] = [0, 1, 2]):
    """
    计算指定位置的统计信息

    Args:
        draws: [[d0,d1,d2], ...]
        positions: 要分析的[0,1,2]分别对应百/十/个

    Returns:
        {
            position_stat: {
                pos: {
                    'counts': Counter,                     # 数字频次
                    'parity': {'odd': int, 'even': int},   # 奇偶计数
                    'size': {'small': int, 'large': int},  # 大小计数
                    'path012': {0: int, 1: int, 2: int},   # 012路分布
                    'last_observed': List[int],            # 最近出现期数倒序
                }
            },
            historical_avg: {                         # 历史平均值（用于偏差计算）
                'parity_ratio': {'odd': float, 'even': float},
                'size_ratio': {'small': float, 'large': float},
                'path012_ratio': {0: float, 1: float, 2: float}
            }
        }
    """
    n = len(draws)
    position_stat = {}

    for pos in positions:
        digit_counts = Counter()
        # 使用整数键进行内部计数，然后再转换为输出格式
        parity_int = {0: 0, 1: 0}
        size_int = {0: 0, 1: 0}
        path012 = {0: 0, 1: 0, 2: 0}
        last_observed = [-1] * 10  # 记录每个数字最近出现的期数

        for idx, rec in enumerate(draws):
            d = rec[pos]
            digit_counts[d] += 1

            p = _parity_pattern(d)
            parity_int[p] += 1

            s = _size_pattern(d)
            size_int[s] += 1

            pt = _path012_pattern(d)
            path012[pt] += 1

            last_observed[d] = idx

        # 转换为输出格式（使用字符串键'odd'/'even'和'small'/'large'）
        parity_out = {'odd': parity_int[1], 'even': parity_int[0]}
        size_out = {'small': size_int[0], 'large': size_int[1]}

        position_stat[pos] = {
            'counts': digit_counts,
            'parity': parity_out,
            'size': size_out,
            'path012': path012,
            'last_observed': last_observed,
        }

    # 汇总奇偶/大小/012路到全局用于计算比例
    global_parity_int = {0: 0, 1: 0}
    global_size_int = {0: 0, 1: 0}
    global_path012 = {0: 0, 1: 0, 2: 0}
    for rec in draws:
        for pos_check in positions:
            d = rec[pos_check]
            global_parity_int[_parity_pattern(d)] += 1
            global_size_int[_size_pattern(d)] += 1
            global_path012[_path012_pattern(d)] += 1

    total = len(draws) * len(positions)
    historical_avg = {
        'parity_ratio': {'odd': global_parity_int[1] / total,
                         'even': global_parity_int[0] / total},
        'size_ratio': {'small': global_size_int[0] / total,
                       'large': global_size_int[1] / total},
        'path012_ratio': {k: global_path012[k] / total for k in global_path012},
    }

    return position_stat, historical_avg


def _compute_position_deviations(stat, historical_avg):
    """
    计算各位置各特征的偏差值（观测值 - 期望值）

    Returns:
        {
            pos: {
                'parity_diff': list[float],  # 每个数字的奇偶偏差
                'size_diff': list[float],    # 每个数字的大小偏差
                'path012_diff': list[float]  # 每个数字的012路偏差
            }
        }
    """
    deviations = {}

    for pos in [0, 1, 2]:
        pos_stat = stat[pos]
        parity_ratio_h = historical_avg['parity_ratio']
        size_ratio_h = historical_avg['size_ratio']
        path012_ratio_h = historical_avg['path012_ratio']

        # 本位置总样本数
        n_pos = sum(pos_stat['counts'].values())

        # 计算各位置的奇偶分布
        parity_local = {'odd': pos_stat['parity']['odd'], 'even': pos_stat['parity']['even']}
        size_local = {'small': pos_stat['size']['small'], 'large': pos_stat['size']['large']}
        path012_local = pos_stat['path012']

        parity_ratio_local = {k: v / n_pos if n_pos > 0 else 0.1 for k, v in parity_local.items()}
        size_ratio_local = {k: v / n_pos if n_pos > 0 else 0.1 for k, v in size_local.items()}
        path012_ratio_local = {k: v / n_pos if n_pos > 0 else 0.1 for k, v in path012_local.items()}

        # 计算每个数字的特征偏差（该数字的出现贡献与其所属类别的比例差异）
        parity_diff = []
        size_diff = []
        path012_diff = []

        # 创建整数到字符串的映射
        parity_map = {0: 'even', 1: 'odd'}
        size_map = {0: 'small', 1: 'large'}

        for d in range(10):
            count = pos_stat['counts'].get(d, 0)
            if count == 0:
                parity_diff.append(0)
                size_diff.append(0)
                path012_diff.append(0)
                continue

            p_type = _parity_pattern(d)
            s_type = _size_pattern(d)
            pt_type = _path012_pattern(d)

            # 该数字在当前期次的期望概率 = 该类别在当前周期的占比
            # 偏差 = 实际占比 - 期望占比（标准化后）
            actual_pct = count / n_pos

            # 期望百分比 = 该类别历史比例 × (1/10) 均匀期望基准
            parity_key = parity_map[p_type]
            size_key = size_map[s_type]

            expected_pct_h = parity_ratio_h[parity_key] * 0.1
            expected_pct_local = parity_ratio_local[parity_key] * 0.1
            diff = actual_pct - expected_pct_local

            parity_diff.append(diff)

            expected_pct_h_s = size_ratio_h[size_key] * 0.1
            expected_pct_local_s = size_ratio_local[size_key] * 0.1
            size_diff.append(actual_pct - expected_pct_local_s)

            expected_pct_pt = path012_ratio_h[pt_type] * 0.1
            expected_pct_local_pt = path012_ratio_local[pt_type] * 0.1
            path012_diff.append(actual_pct - expected_pct_local_pt)

        deviations[pos] = {
            'parity_diff': parity_diff,
            'size_diff': size_diff,
            'path012_diff': path012_diff,
        }

    return deviations


# ====================
# 遗漏值分析
# ====================

def _calculate_omission_stats(draws, positions: List[int] = [0, 1, 2]):
    """
    计算各位置各数字的遗漏值统计

    Returns:
        {
            pos: {
                'omission_current': List[float],     # 当前遗漏期数
                'omission_mean': float,              # 历史平均遗漏
                'omission_std': float,               # 标准差
                'cold_index': List[float]             # (当前-平均)/平均 的相对值
            }
        }
    """
    stats = {}

    for pos in [0, 1, 2]:
        current_omission = [-1] * 10
        total_omission_sum = 0
        valid_count = 0

        # 扫描历史，计算每个数字的遗漏
        last_seen = {d: -1 for d in range(10)}

        for idx, rec in enumerate(draws):
            d = rec[pos]
            if last_seen[d] != -1:
                omit = idx - last_seen[d] - 1
                current_omission[d] = omit  # 这里是截至当前的遗漏
                total_omission_sum += omit
                valid_count += 1
            last_seen[d] = idx

        # 最后一个数字的遗漏到当前期
        for d in range(10):
            if current_omission[d] == -1:
                current_omission[d] = len(draws) - last_seen[d] - 1

        # 计算均值和标准差
        om_values = [o for o in current_omission if o > 0]
        mean_om = sum(om_values) / len(om_values) if om_values else 3.0  # 几何分布期望≈9/3=3

        # 计算标准差
        variance = sum((o - mean_om) ** 2 for o in om_values) / len(om_values) if om_values else 0
        std_om = math.sqrt(variance)

        # 计算冷指数（超跌反弹指标）
        cold_index = []
        for d in range(10):
            curr = current_omission[d]
            if mean_om > 0:
                ci = (curr - mean_om) / mean_om
            else:
                ci = 0
            cold_index.append(ci)

        stats[pos] = {
            'omission_current': current_omission,
            'omission_mean': mean_om,
            'omission_std': std_om,
            'cold_index': cold_index,
        }

    return stats


# ====================
# 和值与跨度分析
# =================≥

def _compute_sum_distribution(draws):
    """
    计算所有期和值的分布及正态拟合参数

    Returns:
        {
            'sum_counts': Counter,         # 各和值频次
            'mean_sum': float,             # 和值均值
            'std_sum': float,              # 和值标准差
            'min_sum': int,                # 最小和值
            'max_sum': int                 # 最大和值
        }
    """
    sum_counts = Counter()
    sum_values = []

    for rec in draws:
        s = sum(rec)
        sum_counts[s] += 1
        sum_values.append(s)

    n = len(sum_values)
    mean_sum = sum(sum_values) / n if n > 0 else 13.5
    variance = sum((x - mean_sum) ** 2 for x in sum_values) / n if n > 0 else 0
    std_sum = math.sqrt(variance)

    return {
        'sum_counts': sum_counts,
        'mean_sum': mean_sum,
        'std_sum': std_sum,
        'min_sum': min(sum_values) if sum_values else 0,
        'max_sum': max(sum_values) if sum_values else 27,
    }


def _compute_sum_ma_and_regression(draws, window_ma: int = 10, window_reg: int = 60):
    """
    计算和值的移动平均线和回归中心区间

    Returns:
        {
            'ma_value': float,              # 最近MA和值
            'regression_center': float,     # 回归预测的中心值
            'prediction_interval': Tuple[float, float]  # 置信区间 (low, high)
        }
    """
    if len(draws) < window_ma:
        return {
            'ma_value': 13.5,
            'regression_center': 13.5,
            'prediction_interval': (10, 16),
        }

    # 计算最近期值和值序列
    sums = [sum(rec) for rec in draws[-window_reg:]]

    # MA
    ma = sum(sums[-window_ma:]) / window_ma

    # 线性回归预测中心
    n_reg = len(sums)
    if n_reg >= 2:
        x_vals = list(range(n_reg))
        mean_x = sum(x_vals) / n_reg
        mean_y = sum(sums) / n_reg

        numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(x_vals, sums))
        denominator = sum((x - mean_x) ** 2 for x in x_vals)

        if denominator != 0:
            slope = numerator / denominator
            regression_center = mean_y + slope * (mean_x + 1)  # 预测下一步
        else:
            regression_center = mean_y
    else:
        regression_center = mean(sums) if sums else 13.5

    # 基于正态分布的预测区间（±1.5倍标准差）
    sum_dist = _compute_sum_distribution(draws)
    width = 1.5 * sum_dist['std_sum']
    low = round(regression_center - width, 1)
    high = round(regression_center + width, 1)

    return {
        'ma_value': round(ma, 2),
        'regression_center': round(regression_center, 2),
        'prediction_interval': (round(low), round(high)),
    }


def _compute_suspension_range(draws, recent_n: int = 20):
    """
    计算最近N期的跨度（最大值-最小值）波动范围

    Returns:
        (min_suspension, avg_suspension, max_suspension)
    """
    if len(draws) < recent_n:
        recent_n = len(draws)

    suspensions = []
    for rec in draws[-recent_n:]:
        s = max(rec) - min(rec)
        suspensions.append(s)

    if not suspensions:
        return 5, 5, 5

    return min(suspensions), round(sum(suspensions) / len(suspensions), 1), max(suspensions)


# ====================
# CPT 部分（继承自v10）
# ====================

def _build_cpt(draws, warmup, fb_thresh):
    cpt2 = defaultdict(lambda: Counter())
    tot2 = Counter()
    cpt1 = defaultdict(lambda: Counter())
    tot1 = Counter()

    end = min(warmup, len(draws) - 1)
    for j in range(end - 1):
        prev = _bs_pat(draws[j - 1]) if j > 0 else _bs_pat(draws[0])
        curr = _bs_pat(draws[j])

        key = (prev, curr)
        for d in draws[j + 1]:
            cpt2[key][d] += 1
        tot2[key] += 3

        for d in draws[j + 1]:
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

    prev = _bs_pat(draws[i - 1]) if i > 0 else _bs_pat(draws[0])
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
    top6_set = set(d for d, _ in ranked[:6])
    confidence = ranked[0][1] if ranked else 1.0

    return {
        'nums': [d for d, _ in ranked[:6]],
        'probs': probs,
        'ranked': ranked,
        'confidence': confidence,
        'sample_count': sample_cnt,
        'top6': top6_set,
    }


# ====================
# 融合与增强核心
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


def _apply_position_adjustment(base_scores, position_stats, deviations, omission_stats):
    """
    基于位置特征对基础分数进行修正调整

    规则：
    - 当某位置数字的奇偶/大小/012路偏离显著时，给予额外加分（冷号补偿）
    - 遗漏值大的数字给予"超跌反弹"补偿

    Returns: adjusted_scores (dict)
    """
    adjusted = dict(base_scores)

    # 获取每个位置各数字的综合偏差得分（奇偶+大小+012路的加权和）
    for pos in [0, 1, 2]:
        dev = deviations[pos]
        omit = omission_stats[pos]
        pos_weight = 0.15  # 位置调整的权重

        for d in range(10):
            # 综合三个维度的绝对偏差
            abs_parity = abs(dev['parity_diff'][d])
            abs_size = abs(dev['size_diff'][d])
            abs_path = abs(dev['path012_diff'][d])

            # 偏差综合得分（越大表示越偏离正常分布，可能是机会点）
            bias_score = (abs_parity + abs_size + abs_path) * 3  # 放大系数

            # 冷号补偿（遗漏指数大的加分）
            cold_score = omit['cold_index'][d] * 0.5  # 冷指数贡献

            # 位置特定偏好的数字
            # 如果这个位置该数字显著偏离正常分布 + 是冷号，则加大奖励
            if bias_score > 0.05 or cold_score > 0.5:
                adjusted[d] += bias_score * pos_weight + cold_score * pos_weight

    return adjusted


def _apply_sum_constraint(scores, sum_pred_info, draws):
    """
    根据和值预测中心区间调整分数

    优先保留那些落在高概率和值区间内的组合的候选数字
    """
    adjusted = dict(scores)
    center = sum_pred_info['regression_center']
    low, high = sum_pred_info['prediction_interval']

    # 不直接调整单数字分数，而是通过后续的组合筛选来体现
    # 这里只记录约束信息，不在单分上大幅调整（防止过度修正）
    return adjusted


def _filter_by_suspension(num_set, min_susp, avg_susp, max_susp):
    """
    检查候选6码是否符合跨度要求

    规则：如果某6码组合在所有可能排列中的跨度超出合理范围，减少该码优先级
    """
    # 简单的启发式：6码的跨度应该接近历史平均跨度
    # 计算这6个数字能形成的跨度的可能范围
    sorted_nums = sorted(num_set)
    min_span = sorted_nums[5] - sorted_nums[0]
    max_span = min_span  # 只有这一种跨度的可能性（固定集合）

    # 如果极端跨度（过大或过小），给予轻微惩罚
    penalty = 0.0
    if min_span < min_susp - 1:
        penalty = 0.1
    elif min_span > max_susp + 1:
        penalty = 0.1

    return penalty


# ====================
# 主预测函数（v13.1核心）
# =================≥

def predict_6nums_v13(draws_parsed, cpt_data, i):
    """
    v13.1预测：BS CPT + v7频率 + 多维度增强融合

    返回包含完整分析信息的预测结果
    """
    warmup = CURRENT_PARAMS['warmup']

    # Step 1: 获取基础CPT预测
    cpt_result = _predict_from_cpt(cpt_data, draws_parsed, i)
    cpt_probs = cpt_result['probs']

    # Step 2: 获取v7位置感知频率分数
    pos_freq = _compute_position_freq_scores(draws_parsed, i)
    freq_total = pos_freq['total']

    # Step 3: 计算CPT熵
    entropy = _compute_entropy(cpt_probs)

    # Step 4: 基础自适应融合（同v10）
    fused_base, blend_w = _adaptive_blend(cpt_probs, freq_total, entropy)

    # Step 5: 位置形态分析与遗漏值补偿
    # 使用全部历史数据做统计分析（包括warmup前）
    all_draws = draws_parsed[:i + 1]  # 只用到当前期之前的数据

    # 位置统计
    pos_stat, hist_avg = _position_statistics(all_draws)
    deviations = _compute_position_deviations(pos_stat, hist_avg)

    # 遗漏值分析
    omission_stats = _calculate_omission_stats(all_draws)

    # 应用位置修正
    fused_adjusted = _apply_position_adjustment(fused_base, pos_stat, deviations, omission_stats)

    # Step 6: 和值约束分析
    sum_dist = _compute_sum_distribution(all_draws)
    sum_pred = _compute_sum_ma_and_regression(all_draws)
    min_susp, avg_susp, max_susp = _compute_suspension_range(all_draws, recent_n=30)

    # Step 7: 最终排序取Top-6
    ranked = sorted(fused_adjusted.items(), key=lambda x: x[1], reverse=True)
    top6_set = set(d for d, _ in ranked[:6])

    # 置信度（调整后）
    confidence = ranked[0][1] if ranked else 1.0

    # Zu6/Zu3估算
    zu6_share = sum(fused_adjusted.get(d, 0) for d in top6_set) / 10.0
    zu_liu_rate = zu6_share * 0.1667 * 6
    zu_san_rate = zu6_share * 0.3333 * 3

    return {
        'nums': [d for d, _ in ranked[:6]],
        'scores': fused_adjusted,
        'ranked': ranked,
        'confidence': confidence,
        'sample_count': cpt_result['sample_count'],
        'top6': top6_set,
        'cpt_probs': cpt_probs,
        'freq_scores': freq_total,
        'entropy': entropy,
        'blend_weight': blend_w,
        'zu_liu_rate': zu_liu_rate,
        'zu_san_rate': zu_san_rate,
        # === v13.1 增强信息 ===
        'position_stats': pos_stat,
        'deviations': deviations,
        'omission_stats': omission_stats,
        'sum_distribution': sum_dist,
        'sum_prediction': sum_pred,
        'suspension_range': (min_susp, avg_susp, max_susp),
        'cycle_analysis': _build_cyclic_analysis(all_draws, CURRENT_PARAMS['cycle_length']),
    }


# ====================
# 胆拖推荐生成
# ====================

def generate_dan_tuo_recommendation(result: dict) -> Dict:
    """
    基于v13.1预测结果生成胆拖推荐

    Returns:
        {
            'dan_top3': List[int],                  # 前三独胆（按置信度排序）
            'dan_confidences': List[float],         # 各独胆对应的分数
            'five_code_set': Set[int],              # 组选6码推荐（5码）
            'five_code_reasoning': str,             # 推荐理由
            'position_kill_info': Dict[str, List[int]],  # 各位置杀号
            'golden_10_direct': List[str],          # 黄金10注直选
        }
    """
    # 独胆选择：取融合得分最高的3个数字（同时考虑位置优势）
    ranked = result['ranked']
    dan_top3 = [d for d, _ in ranked[:3]]
    dan_confidences = [v for _, v in ranked[:3]]

    # 5码复式推荐：选取得分最高的5个数字确保组六覆盖率
    five_code_set = set(d for d, _ in ranked[:5])

    # 推荐理由
    five_code_reasoning = f"基于融合得分前5数字，组六预估命中率{result['zu_liu_rate']:.2f}%；" \
                          f"CPT样本量{result['sample_count']}，熵值{result['entropy']:.3f}"

    # 位置杀号分析（基于显著偏离的数字）
    kill_info = {'bai': [], 'shi': [], 'ge': []}
    for pos_name, pos in [('bai', 0), ('shi', 1), ('ge', 2)]:
        dev = result['deviations'][pos]
        # 剔除偏差显著过小的数字（即偏离正常的冷号可能反而需要关注）
        # 这里找的是"热过头"容易回落的数字
        for d in range(10):
            abs_sum = abs(dev['parity_diff'][d]) + abs(dev['size_diff'][d]) + abs(dev['path012_diff'][d])
            if abs_sum > 0.15:  # 显著偏离阈值
                kill_info[pos_name].append(d)
        # 限制杀号数量不超过3个
        kill_info[pos_name] = kill_info[pos_name][:3]

    # 黄金10注直选生成（基于胆拖扩展）
    dan = dan_top3
    other = [d for d in range(10) if d not in dan]
    golden_10 = []

    # 生成含胆的基础组合
    from itertools import permutations

    # 方案1：3个独胆 + 其他数字组成直选
    for d0 in dan:
        for d1 in other:
            for d2 in other:
                if d0 != d1 and d1 != d2 and d0 != d2:
                    num_str = f"{d0}{d1}{d2}"
                    if num_str not in golden_10:
                        golden_10.append(num_str)
                if len(golden_10) >= 10:
                    break
            if len(golden_10) >= 10:
                break
        if len(golden_10) >= 10:
            break

    # 如果不足10注，补充更多组合
    if len(golden_10) < 10:
        for d0 in range(10):
            for d1 in range(10):
                for d2 in range(10):
                    if d0 != d1 and d1 != d2 and d0 != d2:
                        num_str = f"{d0}{d1}{d2}"
                        if num_str not in golden_10:
                            golden_10.append(num_str)
                    if len(golden_10) >= 10:
                        break
                if len(golden_10) >= 10:
                    break
            if len(golden_10) >= 10:
                break

    return {
        'dan_top3': dan_top3,
        'dan_confidences': dan_confidences,
        'five_code_set': sorted(list(five_code_set)),
        'five_code_reasoning': five_code_reasoning,
        'position_kill_info': kill_info,
        'golden_10_direct': golden_10,
    }


# ====================
# 预测入口函数
# ====================

def predict_next_from_text_file(filepath, warmup=None):
    """
    从文本文件加载数据并预测下一期（v13.1版本）
    """
    if warmup is None:
        warmup = CURRENT_PARAMS['warmup']

    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    int_draws = _parse_int_draws(lines)
    if len(int_draws) < warmup + 10:
        raise ValueError(f"有效数据不足: 需要{warmup+10}期，实际只有{len(int_draws)}期")

    records = _parse_records(lines)

    cpt_data = _build_cpt(int_draws, warmup, CURRENT_PARAMS['fallback_threshold'])
    result = predict_6nums_v13(int_draws, cpt_data, len(int_draws) - 1)

    latest_issue = records[-1][0] if records else 'N/A'
    latest_number = records[-1][1] if records else 'N/A'

    recent_results = [
        {'issue': issue, 'number': number}
        for issue, number in records[-30:]
    ]

    # 生成胆拖推荐
    dan_tuo = generate_dan_tuo_recommendation(result)

    return {
        'predicted_6': [str(d) for d in result['nums']],
        'scores': {str(d): round(v, 4) for d, v in result['scores'].items()},
        'ranked': [(str(d), round(v, 4)) for d, v in result['ranked']],
        'confidence': result['confidence'],
        'calibrated_confidence': result['confidence'],  # v13暂同原始置信度
        'sample_count': result['sample_count'],
        'entropy': result['entropy'],
        'entropy_level': 'low' if result['entropy'] < 1.5 else ('medium' if result['entropy'] < 2.5 else 'high'),
        'blend_weight': result['blend_weight'],
        'zu_liu_rate': result['zu_liu_rate'],
        'zu_san_rate': result['zu_san_rate'],
        'recent_results': recent_results,
        'latest_issue': latest_issue,
        'latest_number': latest_number,
        # === v13.1 增强输出 ===
        'dan_top3': dan_tuo['dan_top3'],
        'dan_confidences': dan_tuo['dan_confidences'],
        'five_code_set': dan_tuo['five_code_set'],
        'five_code_reasoning': dan_tuo['five_code_reasoning'],
        'position_kill_info': dan_tuo['position_kill_info'],
        'golden_10_direct': dan_tuo['golden_10_direct'],
        'sum_prediction': result['sum_prediction'],
        'suspension_range': result['suspension_range'],
    }


def classify_type(digits):
    """判断开奖形态"""
    c = Counter(str(d) for d in digits)
    counts = sorted(c.values(), reverse=True)
    if counts[0] == 3:
        return 'baozi'
    elif counts[0] == 2:
        return 'zu3'
    else:
        return 'zu6'


# ====================
# 回测验证函数（支持留10期验证）
# ====================

def run_backtest_with_validation(filepath: str, validation_n: int = 10, start_idx: int = 100):
    """
    运行回测并预留最后validation_n期作为验证集
    计算胆码命中率（Dan Hit Rate）
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    int_draws = _parse_int_draws(lines)
    records = _parse_records(lines)

    if len(int_draws) < start_idx + validation_n + 1:
        raise ValueError("数据不足，无法完成验证回测")

    warmup = CURRENT_PARAMS['warmup']
    cpt_data = _build_cpt(int_draws, warmup, CURRENT_PARAMS['fallback_threshold'])

    # 测试期范围
    test_start = start_idx
    test_end = len(int_draws) - validation_n - 1
    val_start = test_end + 1
    val_end = len(int_draws) - 1

    # 训练集回测
    dan_hits = 0
    dan_trials = 0
    zu6_hits = 0
    zu6_total = 0

    for i in range(test_start, test_end + 1):
        result = predict_6nums_v13(int_draws, cpt_data, i)
        actual = int_draws[i]
        ctype = classify_type(actual)

        # 独胆命中判断（前三胆是否包含开奖的任意一个数字）
        dan_trial_set = set(result['nums'][:3])  # 取前3个预测数字作为独胆候选
        actual_set = set(actual)

        if dan_trial_set & actual_set:
            dan_hits += 1
        dan_trials += 1

        # 组六命中
        if ctype == 'zu6':
            zu6_total += 1
            if set(actual).issubset(result['top6']):
                zu6_hits += 1

    # 验证集（最后N期）
    val_dan_hits = 0
    val_dan_trials = 0
    val_zu6_hits = 0
    val_zu6_total = 0

    for i in range(val_start, val_end + 1):
        result = predict_6nums_v13(int_draws, cpt_data, i)
        actual = int_draws[i]
        ctype = classify_type(actual)

        dan_trial_set = set(result['nums'][:3])
        actual_set = set(actual)

        if dan_trial_set & actual_set:
            val_dan_hits += 1
        val_dan_trials += 1

        if ctype == 'zu6':
            val_zu6_total += 1
            if set(actual).issubset(result['top6']):
                val_zu6_hits += 1

    dan_rate = (dan_hits / dan_trials * 100) if dan_trials > 0 else 0
    val_dan_rate = (val_dan_hits / val_dan_trials * 100) if val_dan_trials > 0 else 0
    zu6_rate = (zu6_hits / zu6_total * 100) if zu6_total > 0 else 0
    val_zu6_rate = (val_zu6_hits / val_zu6_total * 100) if val_zu6_total > 0 else 0

    return {
        'training': {
            'dan_hits': dan_hits,
            'dan_trials': dan_trials,
            'dan_rate': round(dan_rate, 2),
            'zu6_hits': zu6_hits,
            'zu6_total': zu6_total,
            'zu6_rate': round(zu6_rate, 2),
        },
        'validation': {
            'dan_hits': val_dan_hits,
            'dan_trials': val_dan_trials,
            'dan_rate': round(val_dan_rate, 2),
            'zu6_hits': val_zu6_hits,
            'zu6_total': val_zu6_total,
            'zu6_rate': round(val_zu6_rate, 2),
        },
        'improvement_vs_baseline': {
            'dan_improvement_pp': round(dan_rate - 17.0, 2),  # 假设基线~17%
            'zu6_improvement_pp': round(zu6_rate - 16.67, 2), # 理论随机16.67%
        },
    }


if __name__ == '__main__':
    result = predict_next_from_text_file('pl3开奖历史.txt')
    print("=" * 70)
    print("排列三 v13.1 预测增强版（多维度加权评分模型）")
    print("=" * 70)

    print(f"\n最新已开奖: {result['latest_issue']} 期 [{result['latest_number']}]")
    print(f"预测期号:   {int(result['latest_issue']) + 1} 期")

    print(f"\n预测6码: {' '.join(result['predicted_6'])}")
    print(f"置信度:   {result['confidence']:.4f}")
    print(f"CPT样本:  {result['sample_count']} (双期模式)")
    print(f"熵值:     {result['entropy']:.4f} ({result['entropy_level']})")
    print(f"融合权重: v7={result['blend_weight']:.3f}")

    print(f"\n{'数字':>4} | {'融合得分':>10} | {'排名':>6} | {'入选':>4}")
    print("-" * 40)
    for i, (d, v) in enumerate(result['ranked'], 1):
        in_top6 = "Y" if d in result['top6'] else ""
        print(f"  {d}   | {v:>10.4f} | {i:>4d} | {in_top6:>2s}")

    # 胆拖推荐
    print(f"\n{'=' * 70}")
    print("【胆拖推荐】")
    print(f"{'=' * 70}")
    print(f"独胆(3个):     {result['dan_top3']}")
    print(f"独胆置信度:    {result['dan_confidences']}")
    print(f"组选6码(5码):  {result['five_code_set']}")
    print(f"推荐理由:      {result['five_code_reasoning']}")

    # 位置杀号
    print(f"\n【位置杀号】")
    for pos_name, nums in result['position_kill_info'].items():
        pos_name_cn = {'bai': '百位', 'shi': '十位', 'ge': '个位'}[pos_name]
        print(f"  {pos_name_cn}杀号: {nums} (共{len(nums)}个)")

    # 和值预测
    sum_pred = result['sum_prediction']
    print(f"\n【和值预测】")
    print(f"  中心回归值: {sum_pred['regression_center']:.1f}")
    print(f"  移动平均:   {sum_pred['ma_value']:.1f}")
    print(f"  预测区间:   {sum_pred['prediction_interval']}")

    # 跨度分析
    sus_range = result['suspension_range']
    print(f"\n【跨度分析】")
    print(f"  最小跨度:   {sus_range[0]}")
    print(f"  平均跨度:   {sus_range[1]}")
    print(f"  最大跨度:   {sus_range[2]}")

    # 投注建议
    print(f"\n{'=' * 70}")
    print("【投注建议】")
    print(f"{'=' * 70}")

    conf = result['confidence']
    sample = result['sample_count']

    if conf >= 1.2 and sample >= 25:
        level = "强信号"
        amount = "投1倍 (40元)"
        reason = "conf≥1.2 且 CPT样本≥25，精选推荐"
    elif conf >= 1.2 and 15 <= sample < 25:
        level = "中信号"
        amount = "投0.5倍 (20元)"
        reason = "conf≥1.2 但样本偏少，半注试探"
    elif conf >= 3.0 and sample < 25:
        level = "弱信号（谨慎）"
        amount = "投0.5倍 (20元) 或观望"
        reason = f"置信高({conf:.2f})但CPT样本仅{sample}，注意过拟合风险"
    elif sample >= 15:
        level = "低信号"
        amount = "投0.5倍 (20元)"
        reason = "置信偏低，仅作娱乐性投注"
    else:
        level = "极低信号"
        amount = "不投"
        reason = f"CPT样本仅{sample}，信号不可靠"

    print(f"置信等级: {level}")
    print(f"建议策略: 组六复式5码/6码（五码10元，六码20元）")
    print(f"建议金额: {amount}")
    print(f"理由: {reason}")

    print()
    print("  [!] 排列三接近真随机，任何策略长期均为负期望")
    print(f"  [!] v13.1组六预估命中率: {result['zu_liu_rate']:.2f}%（理论随机16.67%）")
    print(f"  [!] 不建议长期大量投入，仅作为娱乐参考")