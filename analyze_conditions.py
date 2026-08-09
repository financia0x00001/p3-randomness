#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
排列三条件概率深度分析
探索不同前期特征对下期开奖结果的影响
"""
import sys
from collections import Counter, defaultdict
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))


def load_data(filepath='pl3开奖历史.txt'):
    issues = []
    draws = []
    dates = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                issue = int(parts[0])
                date = parts[1]
                b, t, g = int(parts[2]), int(parts[3]), int(parts[4])
                issues.append(issue)
                draws.append([b, t, g])
                dates.append(date)
            except ValueError:
                pass
    return issues, draws, dates


def classify_type(draw):
    """判断开奖类型：组三、组六、豹子"""
    unique = set(draw)
    if len(unique) == 1:
        return 'baodizi'
    elif len(unique) == 2:
        return 'zu3'
    else:
        return 'zu6'


def get_sorted_str(draw):
    return ''.join(map(str, sorted(draw)))


def get_number_set(draw):
    return set(draw)


def analyze_condition_probability(issues, draws, dates):
    """分析各种条件下的下期概率分布"""

    results = {}

    # ==============================
    # 条件1：上期形态（组三/组六/豹子）
    # ==============================
    print("\n【条件1：上期形态】")
    shape_conditions = {}

    for i in range(len(draws) - 1):
        current_shape = classify_type(draws[i])
        next_draw = draws[i + 1]

        if current_shape not in shape_conditions:
            shape_conditions[current_shape] = {
                'total': 0,
                'next_shapes': {'zu3': 0, 'zu6': 0, 'baodizi': 0},
                'next_digits': Counter(),
                'next_sorted': Counter()
            }

        sc = shape_conditions[current_shape]
        sc['total'] += 1
        next_shape = classify_type(next_draw)
        sc['next_shapes'][next_shape] += 1
        sc['next_digits'].update(next_draw)
        sc['next_sorted'][get_sorted_str(next_draw)] += 1

    for shape, data in sorted(shape_conditions.items()):
        print(f"\n  上期是{shape}（共{data['total']}期）:")
        print(f"    下期形态分布:")
        for sname, count in data['next_shapes'].items():
            pct = count / data['total'] * 100
            print(f"      {sname}: {count} ({pct:.1f}%)")
        print(f"    下期数字频次 (平均每数{data['total']/10:.1f}):")
        for d in range(10):
            cnt = data['next_digits'].get(d, 0)
            print(f"      数字{d}: {cnt}")

        results[f'shape_prev_{shape}'] = data

    # ==============================
    # 条件2：上期是否包含特定数字
    # ==============================
    print("\n【条件2：上期含特定数字】")
    specific_digits = [0, 5, 6, 2, 7, 3]  # 用户关注的号码

    for digit in specific_digits:
        cond_name = f'digit_prev_{digit}'
        print(f"\n  上期含{digit}：")

        has_digit = {'total': 0, 'no': 0}
        cond_pos = {'total': 0, 'digits': Counter(), 'shapes': defaultdict(int), 'sorted': Counter()}
        cond_neg = {'total': 0, 'digits': Counter(), 'shapes': defaultdict(int), 'sorted': Counter()}

        for i in range(len(draws) - 1):
            if digit in draws[i]:
                has_digit['total'] += 1
                next_draw = draws[i + 1]
                cond_pos['total'] += 1
                cond_pos['digits'].update(next_draw)
                cond_pos['shapes'][classify_type(next_draw)] += 1
                cond_pos['sorted'][get_sorted_str(next_draw)] += 1
            else:
                has_digit['no'] += 1
                next_draw = draws[i + 1]
                cond_neg['total'] += 1
                cond_neg['digits'].update(next_draw)
                cond_neg['shapes'][classify_type(next_draw)] += 1
                cond_neg['sorted'][get_sorted_str(next_draw)] += 1

        avg_exp = cond_pos['total'] / 10 if cond_pos['total'] > 0 else 0
        print(f"    出现次数: {cond_pos['total']} (占所有期次 {has_digit['total']/len(draws)*100:.1f}%)")
        print(f"    下期数字频次 (平均期望{avg_exp:.1f}):")
        for d in range(10):
            cnt = cond_pos['digits'].get(d, 0)
            ratio = cnt / cond_pos['total'] * 100 if cond_pos['total'] > 0 else 0
            marker = ">>>" if cnt > avg_exp * 1.5 else ("<<<" if cnt < avg_exp * 0.5 else "")
            print(f"      数字{d}: {cnt:2d} ({ratio:.1f}%) {marker}")

        results[cond_name] = {
            'pos': cond_pos,
            'neg': cond_neg,
            'total_sampled': has_digit['total']
        }

    # ==============================
    # 条件3：上一期的和值范围
    # ==============================
    print("\n【条件3：期和值范围】")
    sum_ranges = {
        'low': (0, 9),      # 低和值：0-9
        'mid_low': (10, 18),  # 中低：10-18
        'mid_high': (19, 27), # 中高：19-27
        'high': (28, 27)     # 高和值：28-27 (实际上是9-27，这里简化为18-27)
    }

    for range_name, (low, high) in sum_ranges.items():
        cond_sum_name = f'sum_prev_{range_name}'
        print(f"\n  期和值在 {low}-{high}：")

        data = {'total': 0, 'digits': Counter(), 'shapes': defaultdict(int), 'sorted': Counter()}

        for i in range(len(draws) - 1):
            s = sum(draws[i])
            if low <= s <= high:
                data['total'] += 1
                next_draw = draws[i + 1]
                data['digits'].update(next_draw)
                data['shapes'][classify_type(next_draw)] += 1
                data['sorted'][get_sorted_str(next_draw)] += 1

        avg_exp = data['total'] / 10 if data['total'] > 0 else 0
        print(f"    出现次数: {data['total']}")
        print(f"    下期数字频次 (平均期望{avg_exp:.1f}):")
        for d in range(10):
            cnt = data['digits'].get(d, 0)
            ratio = cnt / data['total'] * 100 if data['total'] > 0 else 0
            marker = ">>>" if cnt > avg_exp * 1.5 else ("<<<" if cnt < avg_exp * 0.5 else "")
            print(f"      数字{d}: {cnt:2d} ({ratio:.1f}%) {marker}")

        results[cond_sum_name] = data

    # ==============================
    # 条件4：数字连续性（相邻差值小）
    # ==============================
    print("\n【条件4：上期数字连续度】")

    def calc_continuity(draw):
        """计算数字连续程度（排序后相邻差的和越小越连续）"""
        sorted_draw = sorted(draw)
        diff1 = abs(sorted_draw[0] - sorted_draw[1])
        diff2 = abs(sorted_draw[1] - sorted_draw[2])
        return diff1 + diff2

    continuity_data = {'low_continuity': [], 'high_continuity': []}

    for i in range(len(draws) - 1):
        cont = calc_continuity(draws[i])
        next_draw = draws[i + 1]

        if cont <= 3:  # 连续度高（如012, 123, 023等）
            continuity_data['low_continuity'].append((i, next_draw))
        else:  # 连续度低（如059, 189等）
            continuity_data['high_continuity'].append((i, next_draw))

    for label, items in [('low', continuity_data['low_continuity']), ('high', continuity_data['high_continuity'])]:
        print(f"\n  连续度 {label} ({len(items)}期):")
        if len(items) < 5:
            print("    样本不足")
            continue

        digits = Counter()
        shapes = defaultdict(int)
        sorted_ctr = Counter()

        for _, nd in items:
            digits.update(nd)
            shapes[classify_type(nd)] += 1
            sorted_ctr[get_sorted_str(nd)] += 1

        digits_total = sum(digits.values())
        avg_exp = digits_total / 10.0 if digits else 0
        total = digits_total
        print(f"    总数字数: {total}, 平均期望{avg_exp:.1f}/数字")
        print(f"    下期形态分布:")
        for sname, count in sorted(shapes.items()):
            pct = count / len(items) * 100
            print(f"      {sname}: {count} ({pct:.1f}%)")
        print(f"    下期数字频次:")
        for d in range(10):
            cnt = digits.get(d, 0)
            ratio = cnt / len(items) * 100 if len(items) > 0 else 0
            print(f"      数字{d}: {cnt:2d} ({ratio:.1f}%)")

        results[f'continuity_prev_{label}'] = {
            'count': len(items),
            'digits': dict(digits),
            'shapes': dict(shapes)
        }

    # ==============================
    # 条件5：遗漏值（某个数字连续多期未出）
    # ==============================
    print("\n【条件5：数字长期遗漏】")

    # 计算每个数字的当前遗漏（从最近往前找最后一次出现的位置）
    def calc_omission(draws, digit, max_lookback=50):
        """计算digit在最近max_lookback期内的遗漏情况"""
        omission = max_lookback
        for i in range(len(draws) - 1, -1, -1):
            if digit in draws[i]:
                omission = len(draws) - 1 - i
                break
        return omission

    # 找出近期遗漏较重的数字（最后30期中遗漏超过15期的数字）
    recent_draws = draws[-30:] if len(draws) >= 30 else draws
    omitted_digits = {}
    for d in range(10):
        omit = 0
        for draw in reversed(recent_draws):
            if d not in draw:
                omit += 1
            else:
                break
        if omit >= 5:  # 遗漏5期以上
            omitted_digits[d] = omit

    print(f"  近期遗漏较重的数字: {omitted_digits}")

    # 检查这些遗漏数字出现后的表现
    for digit, omit_count in omitted_digits.items():
        print(f"\n  数字{digit}遗漏{omit_count}期后的情况:")

        # 找到该数字刚刚出现的期次之后
        digit_appear_indices = [i for i, d in enumerate(draws) if digit in d]

        after_digit = []
        for idx in digit_appear_indices[:10]:  # 取最近的10次
            if idx + 1 < len(draws):
                after_digit.append(draws[idx + 1])

        if after_digit:
            digits_counter = Counter()
            for nd in after_digit:
                digits_counter.update(nd)

            print(f"    后续{len(after_digit)}期内各数字频次:")
            for d in range(10):
                cnt = digits_counter.get(d, 0)
                print(f"      数字{d}: {cnt}")

        results[f'omission_prev_digit_{digit}'] = {'omit': omit_count, 'after_digit': after_digit}

    return results


def main():
    print("=" * 70)
    print("  排列三条件概率深度分析")
    print("  探索前期特征与下期开奖的关系")
    print("=" * 70)

    print("\n加载历史数据...")
    issues, draws, dates = load_data()
    print(f"  数据量: {len(draws)} 期 ({issues[0]}-{issues[-1]})")

    print("\n开始分析各种条件模式...")
    results = analyze_condition_probability(issues, draws, dates)

    print("\n" + "=" * 70)
    print("  分析完成!")
    print("=" * 70)

    # 保存结果供后续查看
    import json
    # 注意：不能直接序列化Counter和dict，需要转换
    serializable_results = {}
    for key, val in results.items():
        if isinstance(val, dict):
            serializable_results[key] = {k: (list(v.items()) if isinstance(v, Counter) else v)
                                        for k, v in val.items()}
        elif isinstance(val, Counter):
            serializable_results[key] = list(val.items())
        else:
            serializable_results[key] = val

    with open('condition_analysis_results.json', 'w', encoding='utf-8') as f:
        json.dump(serializable_results, f, ensure_ascii=False, indent=2)

    print(f"  结果已保存至 condition_analysis_results.json")

    return results


if __name__ == '__main__':
    main()