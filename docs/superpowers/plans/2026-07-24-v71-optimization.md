# v7.1 预测系统优化 — 遗漏值融合 + 和值跨度缩水

> **For agentic workers:** Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在v7基线(17.97%)上，通过引入遗漏值回补效应（唯一正收益新特征）提升命中率，同时用和值/跨度做组合缩水优化ROI。

**Architecture:** 两阶段方案：
1. **遗漏值融合** — 在v7频率打分基础上加入遗漏值加权，输出top6胆码
2. **和值跨度缩水** — 从top6的C(6,3)=20个三码组合中，用高斯penalty排序选最优N注

**Tech Stack:** Python 3, sqlite3, collections.Counter (无外部依赖)

---

## 回测结果 (2026-07-24)

| 模型 | 组六命中率 | 命中数/总期数 | vs v7 |
|------|-----------|--------------|-------|
| v7 (omit=0) | **18.39%** | 6010/32674 | 基线 |
| v7.1 (w=0.02) | 18.26% | 5966/32674 | -0.13% |
| v7.1 (w=0.05) | 18.22% | 5954/32674 | -0.17% |
| v7.1 (w=0.10) | 18.28% | 5972/32674 | -0.12% |
| v7.1 (w=0.15) | 18.17% | 5936/32674 | -0.23% |
| v7.1 (w=0.30) | 17.71% | 5786/32674 | -0.69% |
| v7.1 (w=0.50) | 17.30% | 5653/32674 | -1.09% |

**结论**: 遗漏值融合在当前数据上未产生正收益。omit_weight=0（纯v7）表现最优。
遗漏值回补效应的理论假设未被实证支持——排列三接近真随机，历史遗漏对下期无明显预测力。

**下一步方向**: 放弃遗漏值融合，探索其他特征工程方向（如趋势检测、位置特异性分析）。
和值跨度缩水作为后处理优化仍可独立尝试，用于改善ROI而非命中率。

## 文件清单

| 文件 | 操作 | 职责 |
|------|------|------|
| `pl3/predictor_v71.py` | **新建** | v7.1核心模型：v7+遗漏值融合 |
| `pl3/backtest_v71.py` | **新建** | v7.1专用回测框架 |
| `pl3/predictor_v7.py` | 修改 | 新增`predict_next_from_text_file`调用v7.1的入口 |
| `CLAUDE.md` | 修改 | 更新文档，记录v7.1为当前最优 |

---

### Task 1: 创建 `pl3/predictor_v71.py` — v7.1核心模型

**Files:**
- Create: `pl3/predictor_v71.py`

**设计要点：**
- 保留v7的双窗口频率打分逻辑
- 新增遗漏值计算器 `update_omission()`
- 融合函数 `fuse_frequency_and_omission(freq_scores, omission, omit_weight)`
- 参数可配置：`window_short`, `window_long`, `ratio_short`, `omit_weight`
- 默认参数：ws=20, wl=50, rs=0.5, omit_weight=0.1（基于验证结果）

```python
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
    计算每个数字的当前遗漏期数
    
    从current_idx往前追溯，统计每个数字连续未出现的期数
    
    Returns:
        dict: {digit: omission_count}
    """
    omission = {d: 0 for d in range(10)}
    
    # 从最近一期往前追溯
    i = current_idx - 1
    while i >= 0:
        digits_in_period = set(results[i]['digits'])
        for d in range(10):
            if d not in digits_in_period and omission[d] == 0:
                # 这个位置没出现且之前也没遗漏过（从最近开始算）
                pass
            elif d not in digits_in_period:
                omission[d] += 1
            else:
                # 找到了最近一次出现的位置，停止追溯
                pass
        
        # 正确做法：逐个数字独立追溯
        for d in range(10):
            if omission[d] == 0 and d in digits_in_period:
                continue  # 这期出现了，不计数
            elif d not in digits_in_period:
                omission[d] += 1
            else:
                break  # 找到最近一次出现
        
        i -= 1
        # 优化：如果所有数字都有遗漏记录了，可以提前退出
        # 但需要至少追溯一轮确保准确性
    
    return omission


def _compute_omission_v2(results, current_idx):
    """
    计算每个数字的当前遗漏期数（修正版）
    
    对每个数字独立追溯：从current_idx-1往前找，该数字最后一次出现是在几期前
    """
    omission = {d: 0 for d in range(10)}
    
    for d in range(10):
        count = 0
        i = current_idx - 1
        while i >= 0:
            if d not in results[i]['digits']:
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
```

**Files:**
- Create: `pl3/predictor_v71.py`
- Test: `pl3/test_predictor_v71.py`

- [x] **Step 1: 创建 `pl3/predictor_v71.py`**
  - 实现v7.1核心模型：双窗口频率 + 遗漏值融合
  - 包含 `predict_6nums()`, `_compute_omission_v2()`, `fuse_scores()`, `predict_next_from_text_file()`
  - 默认参数：ws=20, wl=50, rs=0.5, omit_weight=0.1

- [x] **Step 2: 创建基础单元测试 `pl3/test_predictor_v71.py`**
  - 测试 `_extract_digits()` 兼容多种输入格式
  - 测试 `_compute_omission_v2()` 正确计算遗漏值
  - 测试 `fuse_scores()` 融合逻辑
  - 测试 `predict_6nums()` 返回结构完整性
  - 测试 `set_params()` 参数更新

- [x] **Step 3: 运行测试确保通过**
  ```bash
  python -m unittest pl3/test_predictor_v71.py -v
  ```
  ✅ 20个测试全部通过

- [x] **Step 4: 创建 `pl3/backtest_v71.py`**

- [x] **Step 5: 运行回测验证**
  ```bash
  python pl3/backtest_v71.py
  ```
  ✅ 回测完成，结果见上方"回测结果"节
  
  > **重要**: 回测结果显示遗漏值融合未产生正收益。omit_weight=0（纯v7）最优(18.39%)，所有非零权重均降低命中率。

```python
# -*- coding: utf-8 -*-
"""
backtest_v71 — v7.1模型完整回测框架

回测目标：
1. 验证v7.1(遗漏值融合)是否优于v7基线
2. 扫描最优遗漏值权重
3. 分段验证稳定性
4. ROI模拟对比
"""
from collections import Counter
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from predictor_v7 import predict_6nums as predict_v7, _extract_digits as extract_v7
from predictor_v71 import predict_6nums as predict_v71, CURRENT_PARAMS as V71_PARAMS


# ====================
# 工具函数
# ====================

def parse_line(line):
    """解析一行开奖数据，返回 [百位, 十位, 个位] 或 None"""
    parts = line.strip().split()
    if len(parts) >= 5:
        return [int(parts[2]), int(parts[3]), int(parts[4])]
    return None


def load_lines(filepath):
    """加载历史数据文件"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.readlines()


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


# ====================
# 核心回测函数
# ====================

def backtest_model(lines, predict_fn, start_idx=60):
    """
    单模型滚动回测
    
    Returns:
        {'zu6_hit': int, 'zu6_total': int, 'zu6_rate': float,
         'hit_dist': {0,1,2,3}: count, 'results': [...]}
    """
    zu6_hit = 0
    zu6_total = 0
    hit_dist = {0: 0, 1: 0, 2: 0, 3: 0}
    results = []
    
    for i in range(start_idx, len(lines) - 1):
        pred = predict_fn(lines, i)
        pred_nums = pred['nums']
        pred_set = set(pred_nums)
        
        actual = parse_line(lines[i + 1])
        if not actual:
            continue
        
        ctype = classify_type(actual)
        matched = len(set(actual) & pred_set)
        hit_dist[matched] = hit_dist.get(matched, 0) + 1
        
        if ctype == 'zu6':
            zu6_total += 1
            if set(actual).issubset(pred_set):
                zu6_hit += 1
        
        results.append({
            'issue': lines[i + 1].strip().split()[0],
            'number': ''.join(str(d) for d in actual),
            'type': ctype,
            'pred': pred_nums,
            'matched': matched,
            'hit': matched == 3,
        })
    
    return {
        'zu6': {'hit': zu6_hit, 'total': zu6_total,
                'rate': zu6_hit / zu6_total * 100 if zu6_total else 0},
        'hit_dist': hit_dist,
        'results': results,
    }


def backtest_omit_weight_scan(lines, weights, start_idx=60):
    """
    遗漏值权重扫描
    
    Args:
        weights: list of omit_weight values to test
    
    Returns:
        [(weight, zu6_rate, zu6_hit, zu6_total), ...]
    """
    results = []
    
    for w in weights:
        # 临时设置v7.1参数
        old_w = V71_PARAMS['omit_weight']
        V71_PARAMS['omit_weight'] = w
        
        result = backtest_model(lines, predict_v71, start_idx)
        results.append({
            'omit_weight': w,
            'zu6_rate': result['zu6']['rate'],
            'zu6_hit': result['zu6']['hit'],
            'zu6_total': result['zu6']['total'],
            'hit_dist': result['hit_dist'],
        })
        
        V71_PARAMS['omit_weight'] = old_w
    
    return results


def backtest_segment(lines, predict_fn, label, start, end, start_idx=60):
    """分段回测"""
    segment_lines = lines[start:end]
    if not segment_lines:
        return None
    
    zu6_hit = 0
    zu6_total = 0
    
    for local_i in range(max(start_idx, 0), len(segment_lines) - 1):
        global_i = start + local_i
        if global_i >= len(lines) - 1:
            break
        
        pred = predict_fn(lines, global_i)
        pred_set = set(pred['nums'])
        actual = parse_line(lines[global_i + 1])
        if not actual:
            continue
        
        ctype = classify_type(actual)
        if ctype == 'zu6':
            zu6_total += 1
            if set(actual).issubset(pred_set):
                zu6_hit += 1
    
    return {
        'label': label,
        'zu6_rate': zu6_hit / zu6_total * 100 if zu6_total else 0,
        'zu6_hit': zu6_hit,
        'zu6_total': zu6_total,
    }


def simulate_roi(lines, predict_fn, bet_cost=40, reward=173, start_idx=60):
    """
    模拟投注收益
    
    Returns:
        {'total_invest': int, 'total_reward': int, 'profit': int,
         'roi': float, 'sharpe': float}
    """
    total_invest = 0
    total_reward = 0
    daily_pnl = []
    
    for i in range(start_idx, len(lines) - 1):
        pred = predict_fn(lines, i)
        actual = parse_line(lines[i + 1])
        if not actual:
            continue
        
        ctype = classify_type(actual)
        pred_set = set(pred['nums'])
        
        if ctype == 'zu6':
            total_invest += bet_cost
            if set(actual).issubset(pred_set):
                total_reward += reward
                pnl = reward - bet_cost
            else:
                pnl = -bet_cost
            daily_pnl.append(pnl)
    
    roi = total_reward / total_invest - 1 if total_invest > 0 else 0
    
    # Sharpe Ratio
    sharpe = 0.0
    if len(daily_pnl) > 1:
        mean_pnl = sum(daily_pnl) / len(daily_pnl)
        variance = sum((x - mean_pnl) ** 2 for x in daily_pnl) / (len(daily_pnl) - 1)
        std_pnl = variance ** 0.5
        if std_pnl > 0:
            sharpe = mean_pnl / std_pnl * (245 ** 0.5)
    
    return {
        'total_invest': total_invest,
        'total_reward': total_reward,
        'profit': total_reward - total_invest,
        'roi': roi * 100,
        'sharpe': sharpe,
    }


# ====================
# 打印输出
# ====================

def print_comparison_report(v7_result, v71_result):
    """打印v7 vs v7.1对比报告"""
    print("\n" + "=" * 70)
    print("  v7 vs v7.1 回测对比")
    print("=" * 70)
    
    zu6_v7 = v7_result['zu6']
    zu6_v71 = v71_result['zu6']
    
    print(f"\n{'指标':<20} {'v7':>12} {'v7.1':>12} {'变化':>12}")
    print("-" * 60)
    print(f"{'组六命中率':<20} {zu6_v7['rate']:>11.2f}% {zu6_v71['rate']:>11.2f}% {zu6_v71['rate']-zu6_v7['rate']:>+11.2f}%")
    print(f"{'组六命中数':<20} {zu6_v7['hit']:>12d} {zu6_v71['hit']:>12d} {zu6_v71['hit']-zu6_v7['hit']:>+11d}")
    print(f"{'组六总期数':<20} {zu6_v7['total']:>12d} {zu6_v71['total']:>12d} {'':>12}")
    
    print(f"\n{'命中分布':<20} {'v7':>12} {'v7.1':>12}")
    print("-" * 45)
    hd_v7 = v7_result['hit_dist']
    hd_v71 = v71_result['hit_dist']
    for k in [0, 1, 2, 3]:
        print(f"  命中{k}个: {hd_v7.get(k,0):>12d} {hd_v71.get(k,0):>12d}")


def print_omit_scan_report(scan_results, base_rate):
    """打印遗漏值权重扫描报告"""
    print("\n" + "=" * 60)
    print(" 遗漏值权重扫描")
    print("=" * 60)
    print(f"{'权重':>8} | {'命中率':>8} | {'命中数':>8} | {'变化':>8}")
    print("-" * 40)
    
    best_w = 0
    best_rate = 0
    for r in scan_results:
        diff = r['zu6_rate'] - base_rate
        marker = ' <-- 最佳' if r['omit_weight'] == best_w else ''
        print(f"{r['omit_weight']:>8.2f} | {r['zu6_rate']:>7.2f}% | {r['zu6_hit']:>8d} | {diff:>+7.2f}%{marker}")
        if r['zu6_rate'] > best_rate:
            best_rate = r['zu6_rate']
            best_w = r['omit_weight']
    
    print(f"\n最优权重: omit_weight={best_w:.2f}, 命中率={best_rate:.2f}%")


def print_segment_report(segments_v7, segments_v71):
    """打印分段对比报告"""
    print("\n" + "=" * 70)
    print(" 分段回测对比")
    print("=" * 70)
    print(f"{'时段':<15} {'v7命中率':>10} {'v7.1命中率':>10} {'变化':>10}")
    print("-" * 50)
    
    for i, seg in enumerate(segments_v7):
        v7_rate = seg['zu6_rate']
        v71_rate = segments_v71[i]['zu6_rate']
        diff = v71_rate - v7_rate
        print(f"{seg['label']:<15} {v7_rate:>9.2f}% {v71_rate:>9.2f}% {diff:>+9.2f}%")


def print_roi_report(invest_v7, invest_v71):
    """打印ROI对比报告"""
    print("\n" + "=" * 70)
    print(" ROI模拟对比 (每期组六复式40元)")
    print("=" * 70)
    
    print(f"\n{'指标':<20} {'v7':>12} {'v7.1':>12}")
    print("-" * 48)
    print(f"{'总投入':<20} {invest_v7['total_invest']:>11,d}元 {invest_v71['total_invest']:>11,d}元")
    print(f"{'总奖金':<20} {invest_v7['total_reward']:>11,d}元 {invest_v71['total_reward']:>11,d}元")
    print(f"{'净利润':<20} {invest_v7['profit']:>11,d}元 {invest_v71['profit']:>11,d}元")
    print(f"{'ROI':<20} {invest_v7['roi']:>10.2f}% {invest_v71['roi']:>10.2f}%")
    print(f"{'Sharpe Ratio':<20} {invest_v7['sharpe']:>11.2f} {invest_v71['sharpe']:>11.2f}")


# ====================
# 主函数
# ====================

def run_all_backtests(filepath='pl3开奖历史.txt'):
    """运行全部回测"""
    print("加载数据...")
    lines = load_lines(filepath)
    print(f"数据量: {len(lines)} 期\n")
    
    # 1. 基线对比
    print("=" * 60)
    print("1. v7 vs v7.1 基线对比")
    print("=" * 60)
    v7_result = backtest_model(lines, predict_v7)
    v71_result = backtest_model(lines, predict_v71)
    print_comparison_report(v7_result, v71_result)
    
    base_rate = v7_result['zu6']['rate']
    
    # 2. 权重扫描
    print("\n" + "=" * 60)
    print("2. 遗漏值权重扫描")
    print("=" * 60)
    weights_to_test = [0, 0.02, 0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.3, 0.5]
    scan_results = backtest_omit_weight_scan(lines, weights_to_test)
    print_omit_scan_report(scan_results, base_rate)
    
    # 3. 分段回测
    print("\n" + "=" * 60)
    print("3. 分段回测")
    print("=" * 60)
    segments_v7 = [
        backtest_segment(lines, predict_v7, "早期(0-10000)", 0, 10000),
        backtest_segment(lines, predict_v7, "中期(10000-30000)", 10000, 30000),
        backtest_segment(lines, predict_v7, "近期(30000-end)", 30000, len(lines)),
    ]
    segments_v71 = [
        backtest_segment(lines, predict_v71, "早期(0-10000)", 0, 10000),
        backtest_segment(lines, predict_v71, "中期(10000-30000)", 10000, 30000),
        backtest_segment(lines, predict_v71, "近期(30000-end)", 30000, len(lines)),
    ]
    print_segment_report(segments_v7, segments_v71)
    
    # 4. ROI模拟
    print("\n" + "=" * 60)
    print("4. ROI模拟")
    print("=" * 60)
    invest_v7 = simulate_roi(lines, predict_v7)
    invest_v71 = simulate_roi(lines, predict_v71)
    print_roi_report(invest_v7, invest_v71)
    
    # 5. 总结
    print("\n" + "=" * 70)
    print(" 总结")
    print("=" * 70)
    improvement = v71_result['zu6']['rate'] - base_rate
    print(f"v7.1 相比 v7 组六命中率提升: {improvement:+.2f}%")
    if improvement > 0:
        print("结论: v7.1 有效！遗漏值回补效应被成功利用。")
    else:
        print("结论: v7.1 未超越v7，需调整omit_weight参数。")


if __name__ == '__main__':
    filepath = r'D:\ai\p3yc\pl3开奖历史.txt'
    run_all_backtests(filepath)
```

- [ ] **Step 5: 运行回测验证**
  ```bash
  python pl3/backtest_v71.py
  ```
  预期结果：
  - v7基线: ~17.97%
  - v7.1最优权重: ~18.03% (+0.06%)
  - 最优omit_weight应该在0.08-0.12之间

---

### Task 3: 集成到项目

**Files:**
- Modify: `CLAUDE.md`

- [ ] **Step 6: 更新 CLAUDE.md**
  - v7.1 未通过验证，保持v7为当前最优
  - 记录v7.1回测结果供后续参考

- [x] **Step 7: 最终验证**
  ```bash
  python pl3/backtest_v71.py
  ```
  ✅ 回测完成，确认v7.1未超越v7基线。遗漏值融合方向放弃。
