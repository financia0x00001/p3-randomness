# -*- coding: utf-8 -*-
"""
diagnose_missing.py — 诊断"组六差一位"现象
"""
import sys
import statistics
from pathlib import Path
from collections import Counter, defaultdict

sys.path.insert(0, str(Path(__file__).parent / 'pl3'))
sys.path.insert(0, str(Path(__file__).parent))

import predictor_v10 as v10


def parse_line(line):
    parts = line.strip().split()
    if len(parts) >= 5:
        try: return [int(parts[2]), int(parts[3]), int(parts[4])]
        except: return None
    return None


def classify_type(digits):
    c = Counter(digits)
    counts = sorted(c.values(), reverse=True)
    if counts[0] == 3: return 'baozi'
    elif counts[0] == 2: return 'zu3'
    else: return 'zu6'


def main():
    filepath = r'D:\ai\p3yc\pl3开奖历史.txt'
    with open(filepath, 'r', encoding='utf-8') as f:
        all_draws = [parsed for line in f if (parsed := parse_line(line))]
    n = len(all_draws)

    # 单次扫描: 每期记录预测结果
    nseg = 6
    hit_dist = Counter()
    zh6_total = 0
    zh6_hit3 = 0
    zh6_hit2 = 0
    missing_rank = Counter()
    score_gaps = []
    missing_digit = Counter()
    zu6_by_seg = {'total': Counter(), 'hit2': Counter(), 'hit3': Counter()}

    for i in range(100, n):
        cpt_data = v10._build_cpt(all_draws, 300, v10.CURRENT_PARAMS['fallback_threshold'])
        result = v10.predict_6nums(all_draws, cpt_data, i)
        ranked = result['ranked']  # 10 items
        top6 = set(d for d, _ in ranked[:6])
        actual = all_draws[i]
        actual_set = set(actual)
        ctype = classify_type(actual)
        matched = len(actual_set & top6)
        hit_dist[matched] += 1
        seg = (i - 100) * nseg // (n - 100)

        if ctype == 'zu6':
            zh6_total += 1
            zu6_by_seg['total'][seg] += 1
            if matched == 3:
                zh6_hit3 += 1
                zu6_by_seg['hit3'][seg] += 1
            elif matched == 2:
                zh6_hit2 += 1
                zu6_by_seg['hit2'][seg] += 1
                miss = list(actual_set - top6)[0]
                missing_digit[miss] += 1
                rank_map = {d: idx + 1 for idx, (d, v) in enumerate(ranked)}
                missing_rank[rank_map.get(miss, 99)] += 1
                score6 = ranked[5][1]
                miss_score = dict(ranked).get(miss, 0)
                score_gaps.append(miss_score - score6)

    total = sum(hit_dist.values())
    print("=" * 80)
    print("  诊断: 6码组六命中结构 (v10, α=0.4, 7584期)")
    print("=" * 80)
    print(f"\n总期数: {total}")
    for m in range(4):
        print(f"  hit{m}: {hit_dist[m]:>5d} ({hit_dist[m]/total*100:.1f}%)")
    print(f"\n组六期: {zh6_total}")
    print(f"  三码全中(hit3): {zh6_hit3:>5d} ({zh6_hit3/zh6_total*100:.2f}%)")
    print(f"  差一位(hit2):   {zh6_hit2:>5d} ({zh6_hit2/zh6_total*100:.2f}%)")
    print(f"  差一位+全中合计:  {(zh6_hit2+zh6_hit3)/zh6_total*100:.2f}%")

    print("\n" + "=" * 80)
    print("  缺失数字的排名分布 (hit2×{}期)".format(zh6_hit2))
    print("=" * 80)
    for r in range(7, 11):
        cnt = missing_rank.get(r, 0)
        pct = cnt / zh6_hit2 * 100 if zh6_hit2 else 0
        print(f"  rank#{r}: {cnt:>5d} ({pct:.1f}%)")

    if score_gaps:
        print(f"\n  缺失数字 vs 第6位 分数差:")
        print(f"    平均: {statistics.mean(score_gaps):.3f}")
        print(f"    中位: {statistics.median(score_gaps):.3f}")
        close = sum(1 for g in score_gaps if abs(g) < 0.1)
        vclose = sum(1 for g in score_gaps if abs(g) < 0.2)
        print(f"    差距<0.1: {close} ({close/zh6_hit2*100:.1f}%)")
        print(f"    差距<0.2: {vclose} ({vclose/zh6_hit2*100:.1f}%)")
        higher = sum(1 for g in score_gaps if g > 0)
        print(f"    缺失分 > 第6位(排序错误): {higher} ({higher/zh6_hit2*100:.1f}%)")

    print(f"\n  缺失数字本身分布:")
    for d in range(10):
        cnt = missing_digit.get(d, 0)
        pct = cnt / zh6_hit2 * 100 if zh6_hit2 else 0
        print(f"    {d}: {cnt:>5d} ({pct:.1f}%)")

    print("\n" + "=" * 80)
    print("  时间趋势")
    print("=" * 80)
    seg_names = ['第1段(最早)', '第2段', '第3段', '第4段', '第5段', '第6段(最近)']
    print(f"\n{'段':<14} | {'组六期':>6} | {'差一位':>6} | {'差一位率':>8} | {'全中':>5} | {'全中率':>8} | {'hit2+hit3':>8}")
    print("  " + "-" * 65)
    for seg in range(nseg):
        t = zu6_by_seg['total'].get(seg, 0)
        h2 = zu6_by_seg['hit2'].get(seg, 0)
        h3 = zu6_by_seg['hit3'].get(seg, 0)
        print(f"{seg_names[seg]:<14} | {t:>6d} | {h2:>6d} | {h2/t*100:>7.2f}% | {h3:>5d} | {h3/t*100:>7.2f}% | {(h2+h3)/t*100:>7.2f}%")


if __name__ == '__main__':
    main()