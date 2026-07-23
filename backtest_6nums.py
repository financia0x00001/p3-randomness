# -*- coding: utf-8 -*-
"""
排列三回测脚本 - 用6个数字匹配最近N期
回测两种玩法: 组三、组六
"""
from collections import Counter

def parse_history(filepath, n):
    records = []
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    for line in lines[-n:]:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        issue = parts[0]
        bai = parts[2]
        shi = parts[3]
        ge = parts[4]
        number = bai + shi + ge
        digits = [bai, shi, ge]
        records.append({'issue': issue, 'number': number, 'digits': digits})
    return records


def classify_type(digits):
    c = Counter(digits)
    counts = sorted(c.values(), reverse=True)
    if counts[0] == 3:
        return '豹子'
    elif counts[0] == 2:
        return '组三'
    else:
        return '组六'


def check_group_six(pred_set, actual_digits):
    """组六: 3个数字各不相同, 预测的6个数字需包含全部3个开奖数字"""
    s = set(actual_digits)
    if len(s) != 3:
        return False
    return s.issubset(pred_set)


def check_group_three(pred_list, actual_digits):
    """组三: 有2个数字相同, 预测的6个数字需覆盖开奖号(含重复)"""
    c = Counter(actual_digits)
    counts = sorted(c.values(), reverse=True)
    if counts[0] != 2:
        return False
    for digit, cnt in c.items():
        if pred_list.count(digit) < cnt:
            return False
    return True


def backtest_last_n(filepath, n, predicted_6):
    records = parse_history(filepath, n)
    pred_set = set(str(d) for d in predicted_6)
    pred_list = list(predicted_6)

    total = len(records)
    gs_total = 0
    gs_hit = 0
    g3_total = 0
    g3_hit = 0
    results = []

    for rec in records:
        digits = rec['digits']
        num_str = rec['number']
        ctype = classify_type(digits)

        is_gs = check_group_six(pred_set, digits)
        is_g3 = check_group_three(pred_list, digits)

        results.append({
            'issue': rec['issue'],
            'number': num_str,
            'type': ctype,
            'group_six_hit': is_gs,
            'group_three_hit': is_g3,
        })

        if ctype == '组六':
            gs_total += 1
            if is_gs:
                gs_hit += 1
        elif ctype == '组三':
            g3_total += 1
            if is_g3:
                g3_hit += 1

    gs_rate = gs_hit / gs_total * 100 if gs_total > 0 else 0
    g3_rate = g3_hit / g3_total * 100 if g3_total > 0 else 0

    return {
        'total': total,
        'group_six': {'total': gs_total, 'hit': gs_hit, 'rate': gs_rate},
        'group_three': {'total': g3_total, 'hit': g3_hit, 'rate': g3_rate},
        'results': results,
    }


def show_detailed_results(r):
    print("\n" + "=" * 70)
    print("回测总期数: {}".format(r['total']))
    print("\n【组六回测】(3个数字各不相同)")
    print("  组六期数: {}".format(r['group_six']['total']))
    print("  命中次数: {}".format(r['group_six']['hit']))
    print("  命中率:   {:.2f}%".format(r['group_six']['rate']))
    print("\n【组三回测】(有2个数字相同)")
    print("  组三期数: {}".format(r['group_three']['total']))
    print("  命中次数: {}".format(r['group_three']['hit']))
    print("  命中率:   {:.2f}%".format(r['group_three']['rate']))
    print("=" * 70)

    print("\n--- 组六未命中详情 ---")
    for res in r['results']:
        if res['type'] == '组六' and not res['group_six_hit']:
            print("  期号 {}: 开奖 {} (未中)".format(res['issue'], res['number']))

    print("\n--- 组三未命中详情 ---")
    for res in r['results']:
        if res['type'] == '组三' and not res['group_three_hit']:
            print("  期号 {}: 开奖 {} (未中)".format(res['issue'], res['number']))


def multi_period_backtest(filepath, predicted_6):
    periods = [5, 10, 15, 20, 25, 30]
    print("\n预测数字: {}".format(sorted(set(str(d) for d in predicted_6))))
    print("=" * 70)
    header = "{:>4} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6}".format(
        "期数", "组六期数", "组六命中", "组六率%", "组三期数", "组三命中", "组三率%")
    print(header)
    print("-" * 70)

    for n in periods:
        r = backtest_last_n(filepath, n, predicted_6)
        gs = r['group_six']
        gt = r['group_three']
        row = "{:>4} | {:>6} | {:>6} | {:>5.1f}% | {:>6} | {:>6} | {:>5.1f}%".format(
            n, gs['total'], gs['hit'], gs['rate'],
            gt['total'], gt['hit'], gt['rate'])
        print(row)


if __name__ == '__main__':
    filepath = r'D:\ai\p3yc\pl3开奖历史.txt'

    # ========== 在这里修改你的6个预测数字 ==========
    PREDICTED_6 = [0, 1, 2, 3, 4, 5]  # 示例: 选0-5这6个数字
    # ==============================================

    print("=" * 70)
    print("排列三回测 - 6数字匹配")
    print("玩法说明:")
    print("  组六: 3个数字各不相同(如123), 6个数字需包含全部3个开奖号")
    print("  组三: 有2个数字相同(如112), 6个数字需覆盖开奖号(含重复)")
    print("=" * 70)

    multi_period_backtest(filepath, PREDICTED_6)

    print()
    r = backtest_last_n(filepath, 30, PREDICTED_6)
    show_detailed_results(r)
