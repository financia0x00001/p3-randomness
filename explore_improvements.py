# -*- coding: utf-8 -*-
"""
探索提升组六命中率的可行方向

目标：从18% → 20%+

需要验证的假设：
1. 短期模式：最近N期是否有可捕捉的模式？
2. 遗漏值极端回归：遗漏超过X期的数字是否更可能开出？
3. 位置相关性：百位和十位之间是否存在微弱关联？
4. 周期性和季节性：某些时间段表现更好？
5. 数字对共现：某些数字对经常一起出现？
6. 和值/跨度约束：虽然v6-design说不行，但也许特定和值区间有用？
7. 机器学习特征：用更多统计特征训练分类器
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'pl3'))

from collections import Counter, defaultdict
import math


def load_lines(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.readlines()


def parse_line(line):
    parts = line.strip().split()
    if len(parts) >= 5:
        return [parts[2], parts[3], parts[4]]
    return None


def classify_type(digits):
    c = Counter(digits)
    counts = sorted(c.values(), reverse=True)
    if counts[0] == 3:
        return 'baozi'
    elif counts[0] == 2:
        return 'zu3'
    else:
        return 'zu6'


def test_omission_extreme_regression(lines):
    """
    假设：遗漏超过15期的数字，下一期出现的概率更高

    虽然整体遗漏值与概率无关，但极端情况（遗漏>15期）可能有回归效应
    """
    print("=" * 70)
    print(" 测试1: 极端遗漏回归效应")
    print("=" * 70)

    # 统计每个数字在不同遗漏值下的下期出现率
    for miss_threshold in [10, 12, 15, 18, 20, 25, 30]:
        hit_count = 0
        total_count = 0
        digit_hits = defaultdict(lambda: defaultdict(int))
        digit_total = defaultdict(lambda: defaultdict(int))

        for i in range(1, len(lines)):
            actual = parse_line(lines[i])
            if not actual:
                continue

            for d in map(str, range(10)):
                # 计算遗漏
                miss = 0
                for j in range(i - 1, -1, -1):
                    p = parse_line(lines[j])
                    if p and d in p:
                        break
                    miss += 1

                if miss >= miss_threshold:
                    digit_total[d][miss_threshold] += 1
                    if d in actual:
                        hit_count += 1
                        digit_hits[d][miss_threshold] += 1
                    total_count += 1

        rate = hit_count / total_count * 100 if total_count > 0 else 0
        theory = 30  # 3个数字/10 = 30%
        print(f"  遗漏>={miss_threshold}: {hit_count}/{total_count} = {rate:.1f}% (理论{theory}%)")

        # 看各个数字的差异
        if total_count > 0:
            max_digit = max(digit_total.keys(),
                          key=lambda d: (digit_hits[d][miss_threshold] / max(digit_total[d][miss_threshold], 1)))
            best_rate = digit_hits[max_digit][miss_threshold] / digit_total[max_digit][miss_threshold] * 100
            print(f"    最高频回归数字: {max_digit} ({best_rate:.1f}%)")


def test_short_window_frequency(lines):
    """
    假设：超短窗口（5-15期）的频率偏差比长窗口更有预测价值

    v6用的是(20+50)双窗口，试试更短的窗口组合
    """
    print("\n" + "=" * 70)
    print(" 测试2: 超短窗口频率分析")
    print("=" * 70)

    window_configs = [
        ("5期单窗", [5]),
        ("10期单窗", [10]),
        ("15期单窗", [15]),
        ("5+10双窗", [5, 10]),
        ("5+15双窗", [5, 15]),
        ("10+15双窗", [10, 15]),
        ("10+20双窗", [10, 20]),
        ("15+30双窗", [15, 30]),
    ]

    for name, windows in window_configs:
        zu6_hit = 0
        zu6_total = 0

        for i in range(max(windows), len(lines) - 1):
            all_d = ''
            for w in windows:
                seg = lines[i - w:i] if i >= w else lines[:i]
                for line in seg:
                    p = parse_line(line)
                    if p:
                        all_d += ''.join(p)

            top6 = [d for d, _ in Counter(all_d).most_common(6)]
            actual = parse_line(lines[i + 1])
            if not actual:
                continue
            ctype = classify_type(actual)

            if ctype == 'zu6' and set(actual).issubset(set(top6)):
                zu6_hit += 1
            if ctype == 'zu6':
                zu6_total += 1

        rate = zu6_hit / zu6_total * 100 if zu6_total > 0 else 0
        print(f"  {name}: {zu6_hit}/{zu6_total} = {rate:.2f}%")

    # 对比v6基线
    print(f"\n  v6基线(20+50): 965/5380 = 17.94%")


def test_weighted_recent(lines):
    """
    假设：近期数据应该比稍早期的数据权重更大
    用指数衰减加权频率
    """
    print("\n" + "=" * 70)
    print(" 测试3: 指数加权频率")
    print("=" * 70)

    for decay in [0.90, 0.85, 0.80, 0.75, 0.70]:
        zu6_hit = 0
        zu6_total = 0

        for i in range(50, len(lines) - 1):
            scores = Counter()
            for j in range(i - 50, i):
                line = lines[j]
                p = parse_line(line)
                if not p:
                    continue
                # 距离越近权重越高
                weight = decay ** (i - j)
                for d in p:
                    scores[d] += weight

            top6 = [d for d, _ in scores.most_common(6)]
            actual = parse_line(lines[i + 1])
            if not actual:
                continue
            ctype = classify_type(actual)

            if ctype == 'zu6' and set(actual).issubset(set(top6)):
                zu6_hit += 1
            if ctype == 'zu6':
                zu6_total += 1

        rate = zu6_hit / zu6_total * 100 if zu6_total > 0 else 0
        print(f"  decay={decay}: {zu6_hit}/{zu6_total} = {rate:.2f}%")

    print(f"  v6基线: 17.94%")


def test_position_cross_reference(lines):
    """
    假设：前几期的开奖数字对当前期有微弱影响
    例如：上一期的百位数字，这期在某个位置出现的概率不同
    """
    print("\n" + "=" * 70)
    print(" 测试4: 跨期位置交叉参考")
    print("=" * 70)

    # 统计上期各位置的数字对本期各位置的影响
    cross_pos = {}
    for i in range(3):
        for j in range(3):
            key = f'prev_{i}_curr_{j}'
            cross_pos[key] = Counter()

    for i in range(1, len(lines)):
        prev = parse_line(lines[i - 1]) if i > 0 else None
        curr = parse_line(lines[i])
        if not prev or not curr:
            continue

        for pi in range(3):
            for ci in range(3):
                pair = (prev[pi], curr[ci])
                cross_pos[f'prev_{pi}_curr_{ci}'][pair] += 1

    # 找最强的位置关联
    print("  最强位置关联 (上期位置X → 本期位置Y):")
    associations = []
    for i in range(3):
        for j in range(3):
            pair_counter = cross_pos[f'prev_{i}_curr_{j}']
            most_common = pair_counter.most_common(5)
            if most_common:
                expected = sum(pair_counter.values()) / len(pair_counter)
                observed = most_common[0][1]
                if expected > 0:
                    lift = observed / expected
                    associations.append((lift, f"pos{i}->{j}",
                                        most_common[0], expected))

    associations.sort(reverse=True)
    for lift, label, top_pair, exp in associations[:10]:
        print(f"  pos{label}: lift={lift:.2f}, top={top_pair} (obs={top_pair[1]}/exp={exp:.1f})")


def test_number_pair_cooccurrence(lines):
    """
    假设：如果某两个数字最近经常一起出现，它们接下来还会一起出现
    """
    print("\n" + "=" * 70)
    print(" 测试5: 数字对共现趋势")
    print("=" * 70)

    # 用最近10期的数字对共现来预测下一期
    zu6_hit = 0
    zu6_total = 0

    for i in range(60, len(lines) - 1):
        # 最近10期的数字对共现计数
        pair_counter = Counter()
        for j in range(i - 10, i):
            p = parse_line(lines[j])
            if p and classify_type(p) == 'zu6':
                # 所有pair
                for a in range(3):
                    for b in range(a + 1, 3):
                        pair = tuple(sorted([p[a], p[b]]))
                        pair_counter[pair] += 1

        # 找出最常共现的数字对，取涉及最多的6个数字
        digit_score = Counter()
        for pair, cnt in pair_counter.items():
            for d in pair:
                digit_score[d] += cnt * 2  # 每个数字在pair中贡献

        top6 = [d for d, _ in digit_score.most_common(6)]

        # 如果top6不足6个，补上最近5期未出现的数字
        if len(top6) < 6:
            recent = set()
            for j in range(i - 5, i):
                p = parse_line(lines[j])
                if p:
                    recent.update(p)
            for d in map(str, range(10)):
                if d not in recent and d not in top6:
                    top6.append(d)
                if len(top6) >= 6:
                    break

        actual = parse_line(lines[i + 1])
        if not actual:
            continue
        ctype = classify_type(actual)

        if ctype == 'zu6':
            zu6_total += 1
            if set(actual).issubset(set(top6)):
                zu6_hit += 1

    rate = zu6_hit / zu6_total * 100 if zu6_total > 0 else 0
    print(f"  基于数字对共现的top6: {zu6_hit}/{zu6_total} = {rate:.2f}%")

    # 对比：最近10期纯频率top6
    zu6_hit2 = 0
    zu6_total2 = 0
    for i in range(60, len(lines) - 1):
        all_d = ''
        for j in range(i - 10, i):
            p = parse_line(lines[j])
            if p:
                all_d += ''.join(p)
        top6 = [d for d, _ in Counter(all_d).most_common(6)]

        actual = parse_line(lines[i + 1])
        if not actual:
            continue
        ctype = classify_type(actual)

        if ctype == 'zu6':
            zu6_total2 += 1
            if set(actual).issubset(set(top6)):
                zu6_hit2 += 1

    rate2 = zu6_hit2 / zu6_total2 * 100 if zu6_total2 > 0 else 0
    print(f"  最近10期纯频率top6: {zu6_hit2}/{zu6_total2} = {rate2:.2f}%")


def test_sum_span_filtering(lines):
    """
    假设：虽然和值/跨度本身不直接预测，但如果结合频率信息可能有用
    例如：过滤掉极端和值的组合
    """
    print("\n" + "=" * 70)
    print(" 测试6: 和值区间过滤")
    print("=" * 70)

    # 统计开奖号码的和值分布
    sum_dist = Counter()
    for line in lines:
        p = parse_line(line)
        if p:
            s = int(p[0]) + int(p[1]) + int(p[2])
            sum_dist[s] += 1

    total = sum(sum_dist.values())
    print(f"  和值分布:")
    for s in range(0, 28):
        cnt = sum_dist.get(s, 0)
        pct = cnt / total * 100
        bar = '#' * int(pct * 3)
        print(f"    和值{s:2d}: {cnt:4d} ({pct:.2f}%) {bar}")

    # 尝试只接受和值在8-18之间的预测（覆盖约80%的开奖）
    # 但这需要改变预测逻辑 — 从top6变成满足和值约束的top6
    # 先统计和值在8-18的占比
    normal_sum = sum(cnt for s, cnt in sum_dist.items() if 8 <= s <= 18)
    print(f"\n  和值8-18占比: {normal_sum}/{total} = {normal_sum/total*100:.1f}%")

    # 如果预测时强制和值在8-18范围内选top6，会排除多少真实开奖？
    abnormal_sum = total - normal_sum
    print(f"  和值异常(会被排除): {abnormal_sum}/{total} = {abnormal_sum/total*100:.1f}%")


def test_last_n_patterns(lines):
    """
    假设：观察最近3期的开奖模式，结合历史相似模式找出规律
    """
    print("\n" + "=" * 70)
    print(" 测试7: 近期形态分析")
    print("=" * 70)

    # 统计最近3期的形态特征
    patterns = Counter()
    for line in lines[-30:]:
        p = parse_line(line)
        if p:
            ctype = classify_type(p)
            sum_val = sum(int(x) for x in p)
            span = max(int(x) for x in p) - min(int(x) for x in p)
            patterns[(ctype, sum_val // 5, span // 3)] += 1

    print(f"  最近30期的形态分布:")
    for (ctype, s_bin, span_bin), cnt in patterns.most_common():
        print(f"    {ctype}, 和值bin={s_bin}, 跨度bin={span_bin}: {cnt}期")

    # 尝试：根据最近3期的和值趋势预测
    # 和值是否有均值回归？
    recent_sums = []
    for line in lines[-30:]:
        p = parse_line(line)
        if p:
            recent_sums.append(sum(int(x) for x in p))

    print(f"\n  最近30期和值序列: {recent_sums}")
    print(f"  平均和值: {sum(recent_sums)/len(recent_sums):.1f} (理论均值13.5)")

    # 如果平均和值偏离13.5较多，下一期和值可能回归
    deviation = abs(sum(recent_sums)/len(recent_sums) - 13.5)
    print(f"  偏离度: {deviation:.1f}")


def test_ml_features(lines):
    """
    尝试用简单的机器学习特征提升预测

    特征列表：
    1. 近期频率 (5/10/20/50期)
    2. 远期频率 (100/200期)
    3. 遗漏值
    4. 位置频率 (该数字在百/十/个位的频率)
    5. 共现频率 (与其他数字一起出现的频率)
    6. 和值偏差
    7. 近期趋势 (最近5期vs最近20期)

    用逻辑回归或简单打分法
    """
    print("\n" + "=" * 70)
    print(" 测试8: 多特征打分模型")
    print("=" * 70)

    def get_features(lines, i):
        """获取每个数字的特征向量"""
        features = {}

        for d in map(str, range(10)):
            feat = {}

            # 1. 各窗口频率
            for w in [5, 10, 20, 50, 100]:
                cnt = 0
                seg = lines[i-w:i] if i >= w else lines[:i]
                for line in seg:
                    p = parse_line(line)
                    if p and d in p:
                        cnt += 1
                feat[f'freq_{w}'] = cnt / (len(seg) * 3) if seg else 0

            # 2. 遗漏值
            miss = 0
            for j in range(i - 1, -1, -1):
                p = parse_line(lines[j])
                if p and d in p:
                    break
                miss += 1
            feat['miss'] = miss

            # 3. 位置频率
            for pos_idx, pos_name in [(2, 'bai'), (3, 'shi'), (4, 'ge')]:
                cnt = 0
                total = 0
                for j in range(max(0, i-50), i):
                    p = parse_line(lines[j])
                    if p:
                        total += 1
                        if p[pos_idx-2] == d:
                            cnt += 1
                feat[f'pos_{pos_name}'] = cnt / total if total > 0 else 0

            # 4. 近期趋势 (5期频率 - 20期频率)
            feat['trend'] = feat['freq_5'] - feat['freq_20']

            # 5. 遗漏倒数 (1/(miss+1))
            feat['miss_inv'] = 1 / (miss + 1)

            features[d] = feat

        return features

    def score_with_features(lines, i, features):
        """用特征打分"""
        scores = {}
        for d, feat in features.items():
            s = 0.0
            # 权重分配（需要调优）
            s += feat['freq_10'] * 2.0
            s += feat['freq_20'] * 1.5
            s += feat['freq_50'] * 1.0
            s += feat['miss'] * 0.01  # 遗漏值加分很小
            s += feat['trend'] * 3.0  # 趋势加权
            scores[d] = s
        return scores

    # 测试不同权重组合 — 简化版
    best_rate = 0
    best_config = ""

    for freq10_w in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        for freq20_w in [0.5, 1.0, 1.5, 2.0]:
            for trend_w in [-2, -1, 0, 1, 2, 3, 5]:
                zu6_hit = 0
                zu6_total = 0

                for i in range(100, len(lines) - 1):
                    # 计算各数字得分
                    scores = Counter()

                    # 10期窗口
                    seg10 = lines[i-10:i] if i >= 10 else lines[:i]
                    for line in seg10:
                        p = parse_line(line)
                        if p:
                            for d in p:
                                scores[d] += freq10_w

                    # 20期窗口
                    seg20 = lines[i-20:i] if i >= 20 else lines[:i]
                    for line in seg20:
                        p = parse_line(line)
                        if p:
                            for d in p:
                                scores[d] += freq20_w

                    # 趋势修正：近10期频率 - 远20期频率
                    if trend_w != 0:
                        cnt10 = Counter()
                        cnt20 = Counter()
                        for line in seg10:
                            p = parse_line(line)
                            if p:
                                for d in p:
                                    cnt10[d] += 1
                        for line in seg20:
                            p = parse_line(line)
                            if p:
                                for d in p:
                                    cnt20[d] += 1

                        for d in map(str, range(10)):
                            trend = cnt10.get(d, 0)/30 - cnt20.get(d, 0)/60
                            scores[d] += trend * trend_w * 50

                    top6 = [d for d, _ in scores.most_common(6)]

                    actual = parse_line(lines[i + 1])
                    if not actual:
                        continue
                    ctype = classify_type(actual)

                    if ctype == 'zu6':
                        zu6_total += 1
                        if set(actual).issubset(set(top6)):
                            zu6_hit += 1

                rate = zu6_hit / zu6_total * 100 if zu6_total > 0 else 0
                if rate > best_rate:
                    best_rate = rate
                    best_config = f"f10w={freq10_w},f20w={freq20_w},trend={trend_w}"

    print(f"  最佳配置: {best_config}")
    print(f"  最佳命中率: {best_rate:.2f}%")
    print(f"  v6基线: 17.94%")


if __name__ == '__main__':
    filepath = r'D:\ai\p3yc\pl3开奖历史.txt'
    lines = load_lines(filepath)
    print(f"数据量: {len(lines)} 期\n")

    test_omission_extreme_regression(lines)
    test_short_window_frequency(lines)
    test_weighted_recent(lines)
    test_position_cross_reference(lines)
    test_number_pair_cooccurrence(lines)
    test_sum_span_filtering(lines)
    test_last_n_patterns(lines)
    test_ml_features(lines)
