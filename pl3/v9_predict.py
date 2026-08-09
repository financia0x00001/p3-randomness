# -*- coding: utf-8 -*-
"""
v10_predict — v10模型日常预测入口（v9 + v7频率融合）

用法:
    python pl3/v9_predict.py              # 预测下一期
    python pl3/v9_predict.py --warmup 500 # 指定warmup
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from predictor_v10 import predict_next_from_text_file, CURRENT_PARAMS


def format_prediction(filepath='pl3开奖历史.txt', warmup=None):
    """格式化输出v9预测结果"""
    try:
        result = predict_next_from_text_file(filepath, warmup)
    except ValueError as e:
        print(f"错误: {e}")
        return

    latest_issue = result['latest_issue']
    latest_number = result['latest_number']
    # 计算下一期期号
    next_issue = str(int(latest_issue) + 1)
    pred6 = result['predicted_6']
    confidence = result['confidence']
    sample_count = result['sample_count']
    zu6_rate = result['zu_liu_rate']
    zu3_rate = result['zu_san_rate']

    top6_set = set(pred6)

    print()
    print("=" * 60)
    print("         排列三 v9 预测 (BS CPT)")
    print("=" * 60)

    print(f"\n最新已开奖: {latest_issue} 期  [{latest_number}]")
    print(f"预测期号:   {next_issue} 期")

    print(f"\n预测6码: {' '.join(pred6)}")
    print(f"置信度:   {confidence:.4f}")
    print(f"CPT样本:  {sample_count} (双期模式)")

    # 数字排名表
    print(f"\n{'数字':>4} | {'概率':>8} | {'排名':>6} | {'入选':>4}")
    print("-" * 35)
    for i, (d, v) in enumerate(result['ranked'], 1):
        in_top6 = "Y" if d in top6_set else ""
        print(f"  {d}   | {v:>8.4f} | {i:>4d} | {in_top6:>2s}")

    # 最近开奖
    print(f"\n最近10期:")
    for r in result['recent_results'][-10:]:
        print(f"  {r['issue']}: {r['number']}")

    # 投注建议
    print(f"\n{'=' * 60}")
    print("  投注建议")
    print("=" * 60)

    # 投注建议（v10.1 信号分级：置信度×CPT样本数）
    if confidence >= 1.2 and sample_count >= 25:
        level = "强"
        amount = "1倍 (40元)"
        reason = "conf≥1.2 且 CPT样本≥25，精选信号"
    elif confidence >= 1.2 and 15 <= sample_count < 25:
        level = "中"
        amount = "0.5倍 (20元)"
        reason = "conf≥1.2 但样本偏少，半注试探"
    elif confidence >= 3.0 and sample_count < 25:
        level = "弱"
        amount = "0.5倍 (20元) / 观望"
        reason = f"置信高({confidence:.2f})但CPT样本仅{sample_count}，过拟合风险"
    elif sample_count >= 15:
        level = "低"
        amount = "0.5倍 (20元)"
        reason = "置信偏低，仅小注娱乐"
    else:
        level = "极低"
        amount = "不投"
        reason = f"CPT样本仅{sample_count}，信号不可靠"

    print(f"  置信等级: {level}")
    print(f"  建议策略: 组六复式6码")
    print(f"  建议金额: {amount}")
    print(f"  理由: {reason}")
    print()
    print("  [!] 排列三接近真随机，任何策略长期均为负期望")
    print("  [!] v9历史回测组六命中率~19.5%，理论随机16.67%")
    print("  [!] 不建议长期大量投入，仅作为娱乐参考")


if __name__ == '__main__':
    warmup = None
    if '--warmup' in sys.argv:
        idx = sys.argv.index('--warmup') + 1
        if idx < len(sys.argv):
            warmup = int(sys.argv[idx])

    filepath = 'pl3开奖历史.txt'
    if len(sys.argv) > 1 and sys.argv[1] != '--warmup':
        filepath = sys.argv[1]

    format_prediction(filepath, warmup)
