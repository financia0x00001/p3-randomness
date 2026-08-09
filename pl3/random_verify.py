# -*- coding: utf-8 -*-
"""
随机验证测试 — 从近期数据中随机选取N期，用v10模型回测验证

用法：
  python pl3/random_verify.py          # 默认20期
  python pl3/random_verify.py 10       # 10期
  python pl3/random_verify.py 30       # 30期
"""
import random
import math
from collections import Counter
from pathlib import Path

sys_path_add = str(Path(__file__).parent)
if sys_path_add not in __import__('sys').path:
    __import__('sys').path.insert(0, sys_path_add)

from predictor_v10 import (
    _parse_int_draws,
    _build_cpt,
    predict_6nums,
    classify_type,
    CURRENT_PARAMS,
)


def load_draws(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    return _parse_int_draws(lines), lines


def stratified_random_sample(draws, lines, n_samples, seed=42):
    """
    分层随机抽样：将数据按时间分为若干段，每段随机抽取一期，
    保证样本覆盖整个时间范围，避免集中在某一时期。
    """
    # 先构建 issue -> (digits, global_idx) 的映射
    records = []  # list of (issue, digits)
    seen_issues = set()
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        issue = parts[0]
        if issue in seen_issues:
            continue
        try:
            d0, d1, d2 = int(parts[2]), int(parts[3]), int(parts[4])
            records.append((issue, [d0, d1, d2]))
            seen_issues.add(issue)
        except ValueError:
            continue

    # draws 和 records 应该一一对应
    n = len(records)
    if n == 0:
        return []

    # 分层抽样
    start_idx = max(100, n // 10)  # 至少跳过前10%（保证warmup）
    end_idx = n - 1
    available = list(range(start_idx, end_idx + 1))

    rng = random.Random(seed)
    # 均匀分段抽样
    segment_size = max(1, len(available) // n_samples)
    indices = []
    for i in range(n_samples):
        seg_start = start_idx + i * segment_size
        seg_end = min(seg_start + segment_size, end_idx)
        if seg_end <= seg_start:
            seg_end = seg_start + 1
        seg_end = min(seg_end, len(records) - 1)
        if seg_start < seg_end and seg_start < len(records):
            idx = rng.randint(seg_start, seg_end)
            indices.append(idx)

    indices = sorted(set(indices))  # 去重+排序

    # 构建结果
    samples = []
    for idx in indices:
        if idx < len(records):
            issue, digits = records[idx]
            issue_num = int(issue) if issue.isdigit() else 0
            samples.append((issue, digits, issue_num, idx))

    return samples


def run_verify(n_samples=20, seed=42):
    filepath = r'D:\ai\p3yc\pl3开奖历史.txt'
    print(f"\n{'='*70}")
    print(f"  v10 模型随机验证报告")
    print(f"{'='*70}")
    print(f"  样本数: {n_samples}")
    print(f"  随机种子: {seed}")
    print(f"  模型参数: alpha={CURRENT_PARAMS['blend_alpha']}, "
          f"entropy_thr={CURRENT_PARAMS['entropy_threshold']}")
    print(f"{'='*70}\n")

    draws, lines = load_draws(filepath)
    print(f"总数据量: {len(draws)} 期\n")

    # 抽样
    samples = stratified_random_sample(draws, lines, n_samples, seed)
    print(f"有效样本: {len(samples)} 期\n")

    # 构建CPT（用最大索引构建）
    max_idx = max(s[3] for s in samples)
    warmup = CURRENT_PARAMS['warmup']
    cpt_data = _build_cpt(draws, max(warmup, max_idx + 50), CURRENT_PARAMS['fallback_threshold'])

    # 逐期预测
    results = []
    zu6_total = 0
    zu6_hit = 0
    zu3_total = 0
    baozi_total = 0
    hit_dist = Counter()
    correct_top = []  # (期号, 预测top6, 实际号码, 命中几个)
    wrong_calls = []  # 不该投却投了的

    for issue, digits, issue_num, idx in samples:
        result = predict_6nums(draws, cpt_data, idx)
        pred_set = result['top6']
        actual_set = set(digits)
        matched = len(actual_set & pred_set)

        ctype = classify_type(digits)
        is_zu6 = (ctype == 'zu6')

        if is_zu6:
            zu6_total += 1
            if actual_set.issubset(pred_set):
                zu6_hit += 1

        hit_dist[matched] += 1

        entropy = result['entropy']
        confidence = result['confidence']
        sample_count = result['sample_count']
        blend_w = result['blend_weight']

        record = {
            'issue': issue,
            'digits': digits,
            'ctype': ctype,
            'pred6': sorted(pred_set),
            'matched': matched,
            'entropy': entropy,
            'confidence': confidence,
            'sample_count': sample_count,
            'blend_weight': blend_w,
        }
        results.append(record)

        # 评估投注建议
        should_bet = False
        bet_level = 0  # 0=不投, 0.5=半倍, 1=1倍, 2=2倍
        reason = ""

        if sample_count >= 20 and confidence >= 3.0:
            should_bet = True
            bet_level = 2
            reason = "高置信"
        elif sample_count >= 10 and confidence >= 1.5:
            should_bet = True
            bet_level = 1
            reason = "中置信"
        elif sample_count >= 5:
            should_bet = True
            bet_level = 0.5
            reason = "低置信"
        elif sample_count < 5:
            reason = "样本不足，不投"
        else:
            reason = "信号弱，不投"

        record['should_bet'] = should_bet
        record['bet_level'] = bet_level
        record['reason'] = reason

        # 计算盈亏
        if should_bet and is_zu6:
            cost = 40 * bet_level
            # 组六复式6码中组六奖173元
            pnl = 173 * bet_level - cost
            record['pnl'] = pnl
        elif should_bet and not is_zu6:
            # 组三/豹子，组六全输
            cost = 40 * bet_level
            record['pnl'] = -cost
        else:
            record['pnl'] = 0

        correct_top.append(record)

    # ========== 统计汇总 ==========
    total_pnl = sum(r['pnl'] for r in results)
    bet_count = sum(1 for r in results if r['should_bet'])
    bet_pnl = sum(r['pnl'] for r in results if r['should_bet'])
    no_bet_count = len(results) - bet_count

    # 连续未命中统计
    max_streak_miss = 0
    cur_streak_miss = 0
    max_streak_hit = 0
    cur_streak_hit = 0
    streaks_miss = []
    streaks_hit = []

    for r in results:
        if r['matched'] > 0:
            cur_streak_hit += 1
            max_streak_hit = max(max_streak_hit, cur_streak_hit)
            cur_streak_miss = 0
        else:
            cur_streak_miss += 1
            max_streak_miss = max(max_streak_miss, cur_streak_miss)
            cur_streak_hit = 0

    # 按命中数分类
    perfect = [r for r in results if r['matched'] == 3]
    two_hit = [r for r in results if r['matched'] == 2]
    one_hit = [r for r in results if r['matched'] == 1]
    zero_hit = [r for r in results if r['matched'] == 0]

    # 不同置信度下的表现
    high_conf = [r for r in results if r['bet_level'] >= 2]
    mid_conf = [r for r in results if r['bet_level'] == 1]
    low_conf = [r for r in results if r['bet_level'] == 0.5]

    # ========== 输出报告 ==========
    print("\n" + "=" * 70)
    print("  一、整体统计")
    print("=" * 70)
    print(f"  总期数:           {len(results)} 期")
    print(f"  组六期数:         {zu6_total} 期")
    print(f"  组三期数:         {zu3_total} 期（实际由分类决定）")
    print(f"  豹子期数:         {baozi_total} 期（实际由分类决定）")
    print()

    # 类型分布
    type_dist = Counter(r['ctype'] for r in results)
    print(f"  开奖类型分布:")
    for t in ['zu6', 'zu3', 'baozi']:
        print(f"    {t:>6}: {type_dist.get(t, 0):>3} 期 ({type_dist.get(t, 0)/len(results)*100:.1f}%)")

    print()
    print(f"  组六命中率:       {zu6_hit}/{zu6_total} = {zu6_hit/zu6_total*100:.2f}% "
          f"(理论随机: 16.67%)" if zu6_total > 0 else "  无组六样本")

    print(f"\n  命中数分布:")
    for m in [3, 2, 1, 0]:
        cnt = hit_dist[m]
        bar = '█' * cnt
        print(f"    命中{m}个: {cnt:>3} 期 ({cnt/len(results)*100:.1f}%) {bar}")

    print(f"\n  投注统计:")
    print(f"    建议投注:       {bet_count} 期 ({bet_count/len(results)*100:.1f}%)")
    print(f"    建议不投:       {no_bet_count} 期 ({no_bet_count/len(results)*100:.1f}%)")
    print(f"    总盈亏:         {total_pnl:+.1f} 元")
    print(f"    投注盈亏:       {bet_pnl:+.1f} 元")

    # 期望回报
    if bet_count > 0:
        avg_pnl_per_bet = bet_pnl / bet_count
        cost_per_bet = 40  # 基础成本
        print(f"    平均每注盈亏:   {avg_pnl_per_bet:+.1f} 元")
        print(f"    期望回报率:     {(1 + avg_pnl_per_bet/cost_per_bet)*100:.1f}%")

    print(f"\n  连败最长:         {max_streak_miss} 期")
    print(f"  连胜最长:         {max_streak_hit} 期")

    # 各置信度表现
    print(f"\n  各置信度表现:")
    print(f"    {'置信度':>10} | {'期数':>5} | {'命中':>5} | {'命中率':>7} | {'盈亏':>8}")
    print(f"    {'-'*10}-+-{'-'*5}-+-{'-'*5}-+-{'-'*7}-+-{'-'*8}")
    for label, conf_list in [('高(2x)', high_conf), ('中(1x)', mid_conf), ('低(0.5x)', low_conf)]:
        if not conf_list:
            continue
        c_hit = sum(1 for r in conf_list if r['matched'] > 0)
        c_pnl = sum(r['pnl'] for r in conf_list)
        # 命中率按组六期数算
        c_zu6 = sum(1 for r in conf_list if r['ctype'] == 'zu6')
        c_zu6_hit = sum(1 for r in conf_list if r['ctype'] == 'zu6' and set(r['digits']).issubset(r['pred6']))
        rate = c_zu6_hit / c_zu6 * 100 if c_zu6 > 0 else 0
        print(f"    {label:>10} | {len(conf_list):>5} | {c_hit:>5} | {rate:>6.1f}% | {c_pnl:>+7.1f}元")

    # ========== 详细列表 ==========
    print("\n" + "=" * 70)
    print("  二、逐期详情")
    print("=" * 70)
    print(f"  {'期号':>8} | {'开奖':>6} | {'类型':>5} | {'预测6码':>20} | {'命中':>4} | "
          f"{'熵':>6} | {'样本':>4} | {'盈亏':>7}")
    print(f"  {'-'*8}-+-{'-'*6}-+-{'-'*5}-+-{'-'*20}-+-{'-'*4}-+-{'-'*6}-+-{'-'*4}-+-{'-'*7}")

    for r in results:
        digits_str = ''.join(str(d) for d in r['digits'])
        pred_str = ','.join(str(d) for d in r['pred6'])
        bet_marker = '[BET]' if r['should_bet'] else '[PASS]'
        pnl_str = f"{r['pnl']:+.0f}" if r['should_bet'] else '-'
        print(f"  {r['issue']:>8} | {digits_str:>6} | {r['ctype']:>5} | {pred_str:>20} | "
              f"{r['matched']:>4} | {r['entropy']:>6.3f} | {r['sample_count']:>4} | "
              f"{pnl_str:>7} {bet_marker}")

    # ========== 典型案例分析 ==========
    print("\n" + "=" * 70)
    print("  三、典型案例")
    print("=" * 70)

    print(f"\n  【完美命中】预测6码完全覆盖开奖号码(组六):")
    if perfect:
        for r in perfect[:5]:
            digits_str = ''.join(str(d) for d in r['digits'])
            print(f"    期{r['issue']} [{digits_str}] → 预测{sorted(r['pred6'])} | "
                  f"熵={r['entropy']:.3f} | 样本={r['sample_count']} | {r['reason']}")
    else:
        print(f"    无完美命中")

    print(f"\n  【差一点】命中2个数字:")
    if two_hit:
        for r in two_hit[:5]:
            digits_str = ''.join(str(d) for d in r['digits'])
            print(f"    期{r['issue']} [{digits_str}] → 预测{sorted(r['pred6'])} | "
                  f"熵={r['entropy']:.3f} | 样本={r['sample_count']}")
    else:
        print(f"    无")

    print(f"\n  【高置信但错】:")
    wrong_high = [r for r in high_conf if r['matched'] < 3]
    if wrong_high:
        for r in wrong_high[:5]:
            digits_str = ''.join(str(d) for d in r['digits'])
            print(f"    期{r['issue']} [{digits_str}] → 预测{sorted(r['pred6'])} | "
                  f"命中{r['matched']}个 | 熵={r['entropy']:.3f}")
    else:
        print(f"    无（高置信全部正确或没有高置信样本）")

    print(f"\n  【低熵集中案例】（CPT信号强）:")
    low_entropy = sorted(results, key=lambda x: x['entropy'])[:5]
    for r in low_entropy:
        digits_str = ''.join(str(d) for d in r['digits'])
        print(f"    期{r['issue']} [{digits_str}] → 预测{sorted(r['pred6'])} | "
              f"命中{r['matched']}个 | 熵={r['entropy']:.4f} | 融合权重={r['blend_weight']:.3f}")

    # ========== 总结 ==========
    print("\n" + "=" * 70)
    print("  四、总结与评估")
    print("=" * 70)

    zu6_rate = zu6_hit / zu6_total * 100 if zu6_total > 0 else 0
    random_rate = 16.67

    if zu6_rate > random_rate + 2:
        verdict = "[OK] 显著优于随机"
    elif zu6_rate > random_rate:
        verdict = f"[WARN] 略高于随机 (+{zu6_rate-random_rate:.2f}pp)"
    else:
        verdict = f"[X] 低于随机 ({random_rate-zu6_rate:.2f}pp)"

    print(f"\n  组六命中率: {zu6_rate:.2f}% vs 理论随机 {random_rate}%")
    print(f"  评估: {verdict}")

    if bet_pnl > 0:
        print(f"  投注盈亏: +{bet_pnl:.1f}元 [OK] 盈利")
    else:
        print(f"  投注盈亏: {bet_pnl:.1f}元 [X] 亏损")

    if zu6_total > 0 and zu6_hit / zu6_total > 0.18:
        print(f"  模型有效性: 在组六期上表现尚可（>{zu6_hit/zu6_total*100:.1f}%），")
        print(f"             但需长期验证是否稳定。")
    else:
        print(f"  模型有效性: 当前样本下未展现明显优势，")
        print(f"             排列三接近真随机，短期波动正常。")

    print(f"\n  [WARN] 重要提醒:")
    print(f"    - 排列三接近真随机，任何策略长期均为负期望")
    print(f"    - 本次仅为小样本随机验证，不代表长期表现")
    print(f"    - 建议持续跟踪，积累更多数据后再做判断")
    print(f"    - 不建议长期大量投入，仅作为娱乐参考")

    print(f"\n{'='*70}\n")


if __name__ == '__main__':
    import sys
    n = 20
    if len(sys.argv) > 1:
        try:
            n = int(sys.argv[1])
        except ValueError:
            n = 20
    n = max(5, min(30, n))  # 限制在5-30之间

    run_verify(n_samples=n)
