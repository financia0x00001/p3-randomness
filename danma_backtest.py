# -*- coding: utf-8 -*-
"""
终极策略：高置信度 + 胆码组合 + 动态投注额

思路：
1. 只在置信度高时投注（跳过低质量预测）
2. 根据置信度动态调整投注金额和策略
3. 高置信时用胆拖，低置信时用大复式或不投
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'pl3'))

from collections import Counter
from predictor_v6 import predict_6nums, classify_type


def load_lines(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.readlines()


def parse_line(line):
    parts = line.strip().split()
    if len(parts) >= 5:
        return [parts[2], parts[3], parts[4]]
    return None


def simulate_dynamic_strategy(lines):
    """
    动态策略模拟

    规则：
    - confidence >= 1.6: 高置信，用7码组六（70元）
    - 1.4 <= conf < 1.6: 中置信，用胆拖2+5（10元）
    - 1.2 <= conf < 1.4: 低置信，用胆拖2+4（8元）
    - conf < 1.2: 跳过不投
    """
    print("=" * 70)
    print(" 动态策略模拟")
    print("=" * 70)

    invest = 0
    reward = 0
    hits = 0
    total_zu6 = 0
    skip_count = 0
    high_conf = 0
    med_conf = 0
    low_conf = 0
    conf_bins = {'high': [], 'med': [], 'low': []}

    for i in range(100, len(lines) - 1):
        pred = predict_6nums(lines, i)
        conf = pred['confidence']
        actual = parse_line(lines[i + 1])
        if not actual:
            continue
        ctype = classify_type(actual)

        if conf >= 1.6:
            high_conf += 1
            # 7码组六
            invest += 70
            if ctype == 'zu6':
                total_zu6 += 1
                if set(actual).issubset(pred['nums']):
                    reward += 173
                    hits += 1
                    conf_bins['high'].append(1)
                else:
                    conf_bins['high'].append(0)
        elif conf >= 1.4:
            med_conf += 1
            # 胆拖2+5
            ranked = pred['ranked']
            dan = [ranked[0][0], ranked[1][0]]
            tuo = [d for d, _ in ranked[2:7]]
            invest += 10
            if ctype == 'zu6':
                total_zu6 += 1
                actual_set = set(actual)
                if actual_set.issuperset(set(dan)):
                    remaining = actual_set - set(dan)
                    if remaining.intersection(set(tuo)):
                        reward += 173
                        hits += 1
                        conf_bins['med'].append(1)
                    else:
                        conf_bins['med'].append(0)
                else:
                    conf_bins['med'].append(0)
        elif conf >= 1.2:
            low_conf += 1
            # 胆拖2+4
            ranked = pred['ranked']
            dan = [ranked[0][0], ranked[1][0]]
            tuo = [d for d, _ in ranked[2:6]]
            invest += 8
            if ctype == 'zu6':
                total_zu6 += 1
                actual_set = set(actual)
                if actual_set.issuperset(set(dan)):
                    remaining = actual_set - set(dan)
                    if remaining.intersection(set(tuo)):
                        reward += 173
                        hits += 1
                        conf_bins['low'].append(1)
                    else:
                        conf_bins['low'].append(0)
                else:
                    conf_bins['low'].append(0)
        else:
            skip_count += 1

    roi = reward / invest - 1 if invest > 0 else 0
    hit_rate = hits / total_zu6 * 100 if total_zu6 > 0 else 0

    print(f"\n总期数: {len(lines) - 100}")
    print(f"  高置信(>=1.6): {high_conf}期 -> 7码组六")
    print(f"  中置信(1.4-1.6): {med_conf}期 -> 胆拖2+5")
    print(f"  低置信(1.2-1.4): {low_conf}期 -> 胆拖2+4")
    print(f"  跳过(<1.2): {skip_count}期 ({skip_count/(high_conf+med_conf+low_conf)*100:.0f}%)")
    print(f"\n组六期数: {total_zu6}")
    print(f"命中: {hits}, 命中率: {hit_rate:.1f}%")
    print(f"投入: {invest:,}元")
    print(f"奖金: {reward:,}元")
    print(f"利润: {reward-invest:,}元")
    print(f"ROI: {roi*100:.1f}%")

    # 各置信度段表现
    for label, bins in [('高置信', conf_bins['high']), ('中置信', conf_bins['med']), ('低置信', conf_bins['low'])]:
        if sum(bins) > 0:
            rate = sum(bins) / len(bins) * 100
            print(f"  {label}: 命中{sum(bins)}/{len(bins)} = {rate:.1f}%")


def simulate_aggressive_strategy(lines):
    """
    激进策略：不同置信度阈值下的最优选择

    测试各种阈值组合，找到最优策略
    """
    print(f"\n{'='*70}")
    print(" 激进策略搜索：不同置信度阈值 + 投注组合")
    print("=" * 70)

    results = []

    for skip_thresh in [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]:
        for high_method in ['7码', '8码', '6码']:
            for med_method in ['胆拖2+5', '胆拖2+4', '6码']:
                invest = 0
                reward = 0
                hits = 0
                total_zu6 = 0

                for i in range(100, len(lines) - 1):
                    pred = predict_6nums(lines, i)
                    conf = pred['confidence']

                    if conf < skip_thresh:
                        continue

                    actual = parse_line(lines[i + 1])
                    if not actual:
                        continue
                    ctype = classify_type(actual)
                    if ctype != 'zu6':
                        continue

                    total_zu6 += 1

                    if conf >= 1.5:
                        # 高置信
                        if high_method == '8码':
                            invest += 112
                            if set(actual).issubset(pred['nums']):
                                reward += 173
                                hits += 1
                        elif high_method == '7码':
                            invest += 70
                            if set(actual).issubset(pred['nums']):
                                reward += 173
                                hits += 1
                        else:
                            invest += 40
                            if set(actual).issubset(pred['nums']):
                                reward += 173
                                hits += 1
                    else:
                        # 中低置信
                        if med_method == '胆拖2+5':
                            ranked = pred['ranked']
                            dan = [ranked[0][0], ranked[1][0]]
                            tuo = [d for d, _ in ranked[2:7]]
                            invest += 10
                            actual_set = set(actual)
                            if actual_set.issuperset(set(dan)):
                                remaining = actual_set - set(dan)
                                if remaining.intersection(set(tuo)):
                                    reward += 173
                                    hits += 1
                        elif med_method == '胆拖2+4':
                            ranked = pred['ranked']
                            dan = [ranked[0][0], ranked[1][0]]
                            tuo = [d for d, _ in ranked[2:6]]
                            invest += 8
                            actual_set = set(actual)
                            if actual_set.issuperset(set(dan)):
                                remaining = actual_set - set(dan)
                                if remaining.intersection(set(tuo)):
                                    reward += 173
                                    hits += 1
                        else:
                            invest += 40
                            if set(actual).issubset(pred['nums']):
                                reward += 173
                                hits += 1

                if invest > 0 and total_zu6 > 0:
                    roi = reward / invest - 1
                    profit = reward - invest
                    results.append({
                        'skip_thresh': skip_thresh,
                        'high_method': high_method,
                        'med_method': med_method,
                        'invest': invest,
                        'reward': reward,
                        'profit': profit,
                        'roi': roi,
                        'hits': hits,
                        'total': total_zu6,
                        'hit_rate': hits / total_zu6 * 100,
                        'periods_bet': sum(1 for i in range(100, len(lines)-1)
                                          if predict_6nums(lines, i)['confidence'] >= skip_thresh),
                    })

    # 按利润排序
    results.sort(key=lambda x: x['profit'], reverse=True)

    print(f"\n{'排名':<5} {'跳过阈值':>8} {'高置信方法':>8} {'中低方法':>8} "
          f"{'投入':>10} {'利润':>10} {'ROI':>8} {'命中率':>8}")
    print("-" * 90)
    for idx, r in enumerate(results[:20], 1):
        print(f"{idx:<5} {r['skip_thresh']:>8.1f} {r['high_method']:>8} {r['med_method']:>8} "
              f"{r['invest']:>10,d} {r['profit']:>10,d} {r['roi']*100:>7.1f}% {r['hit_rate']:>7.1f}%")

    # 找正ROI的策略
    positive_roi = [r for r in results if r['roi'] > 0]
    print(f"\n正ROI策略数: {len(positive_roi)}/{len(results)}")
    if positive_roi:
        print(f"前5个正ROI策略:")
        for r in positive_roi[:5]:
            print(f"  跳过>{r['skip_thresh']}, 高={r['high_method']}, 中低={r['med_method']}")
            print(f"    投入{r['invest']:,}, 利润{r['profit']:,}, ROI={r['roi']*100:.1f}%")
    else:
        print("  没有正ROI策略！")
        print("  这意味着即使最优策略，长期来看也是亏损的。")
        print("  但这不代表没有改进空间——我们可以继续优化预测模型。")


if __name__ == '__main__':
    filepath = r'D:\ai\p3yc\pl3开奖历史.txt'
    lines = load_lines(filepath)
    print(f"数据量: {len(lines)} 期\n")
    simulate_dynamic_strategy(lines)
    simulate_aggressive_strategy(lines)
