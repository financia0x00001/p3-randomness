#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
排列三历史模式深度分析
分析特定数字序列的前后规律
支持精确顺序匹配和组六（排序后）匹配
"""
import sys
from collections import Counter, defaultdict
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))


def load_data(filepath="pl3开奖历史.txt"):
    issues = []
    draws = []
    dates = []
    with open(filepath, "r", encoding="utf-8") as f:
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


def get_sorted_str(draw):
    return "".join(map(str, sorted(draw)))


def analyze_pattern(issues, draws, dates, pattern, mode="both"):
    print("\n" + "=" * 60)
    print("  分析模式:", pattern, "(模式类型:", mode + ")")
    print("=" * 60)

    exact_indices = []
    sorted_indices = []

    for i, draw in enumerate(draws):
        if mode == "exact" or mode == "both":
            if str(draw[0]) + str(draw[1]) + str(draw[2]) == pattern:
                exact_indices.append(i)
        if mode == "sorted" or mode == "both":
            if get_sorted_str(draw) == pattern:
                sorted_indices.append(i)

    if mode == "both":
        all_indices = set(exact_indices + sorted_indices)
        print("  精确匹配出现次数:", len(exact_indices))
        print("  组六匹配出现次数:", len(sorted_indices))
        print("  合计出现次数:", len(all_indices))
        indices = sorted(list(all_indices))
    elif mode == "exact":
        indices = exact_indices
    else:
        indices = sorted_indices

    if not indices:
        print("  未找到任何匹配记录")
        return

    print("  出现次数:", len(indices))

    print("\n  --- 具体出现期次 ---")
    for idx, i in enumerate(indices):
        print("  #{}: 第{:6d}期 ({}) {}".format(idx+1, issues[i], dates[i], draws[i]))

    print("\n  --- 前后分布分析 ---")
    before_digits = []
    after_digits = []

    for i in indices:
        start = max(0, i - 5)
        for j in range(start, i):
            before_digits.extend(draws[j])
        end = min(len(draws), i + 6)
        for j in range(i + 1, end):
            after_digits.extend(draws[j])

    before_counter = Counter(before_digits)
    after_counter = Counter(after_digits)
    total_before = len(before_digits)
    total_after = len(after_digits)

    avg_expected = total_before / 10.0

    print("\n  前5期各数字频次 (期望平均 {:.1f}):".format(avg_expected))
    print("  数字 频次 比例 偏差")
    for d in range(10):
        freq = before_counter.get(d, 0)
        ratio = float(freq) / total_before * 100.0 if total_before > 0 else 0.0
        dev = freq - avg_expected
        if dev > 0:
            sign = ">"
        elif dev < 0:
            sign = "<"
        else:
            sign = "="
        print("  {:1d} {:3d} {:5.1f}% {}{:.1f}".format(d, freq, ratio, sign, abs(dev)))

    avg_after = total_after / 10.0
    print("\n  后5期各数字频次 (期望平均 {:.1f}):".format(avg_after))
    print("  数字 频次 比例 偏差")
    for d in range(10):
        freq = after_counter.get(d, 0)
        ratio = float(freq) / total_after * 100.0 if total_after > 0 else 0.0
        dev = freq - avg_after
        if dev > 0:
            sign = ">"
        elif dev < 0:
            sign = "<"
        else:
            sign = "="
        print("  {:1d} {:3d} {:5.1f}% {}{:.1f}".format(d, freq, ratio, sign, abs(dev)))

    before_shapes = {"组三": 0, "组六": 0, "豹子": 0}
    for draw_item in before_digits[:30]:
        if isinstance(draw_item, list):
            s = set(draw_item)
        else:
            s = {draw_item}
        if len(s) == 1:
            before_shapes["豹子"] += 1
        elif len(s) == 2:
            before_shapes["组三"] += 1
        else:
            before_shapes["组六"] += 1

    print("\n  前期形态分布（样本前30期）:")
    for shape, count in before_shapes.items():
        print("   {}: {} 次".format(shape, count))


def main():
    print("=" * 60)
    print("  排列三历史模式深度分析工具")
    print("=" * 60)

    print("\n[1/3] 加载历史数据...")
    issues, draws, dates = load_data()
    print("   总期数:", len(issues), "(", issues[0], "-", issues[-1], ")")

    patterns = ["056", "273"]

    for pattern in patterns:
        print("\n[2/3] 正在分析模式:", pattern)
        analyze_pattern(issues, draws, dates, pattern, mode="both")

    print("\n[3/3] 常见组六组合出现频率（前20名）:")
    all_sorted = [get_sorted_str(d) for d in draws]
    freq = Counter(all_sorted).most_common(20)
    for p, c in freq:
        print("   {}: {}".format(p, c))

    print("\n" + "=" * 60)
    print("  分析完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
