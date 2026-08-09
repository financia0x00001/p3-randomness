# -*- coding: utf-8 -*-
"""
v13_1_predict — v13.1模型日常预测入口（多维度加权评分）

用法:
    python pl3/v13_1_predict.py        # 预测下一期（文本格式）
    python pl3/v13_1_predict.py --json # 预测下一期（JSON格式）
    python pl3/v13_1_predict.py --warmup 500 # 指定warmup
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from predictor_v13_1 import predict_next_from_text_file, CURRENT_PARAMS


def generate_bet_recommendation(result):
    """生成详细的投注建议字典"""
    conf = result['confidence']
    sample = result['sample_count']

    if conf >= 1.2 and sample >= 25:
        level = "强信号"
        amount = "投1倍 (40元，组六6码复式)"
        reason = f"conf={conf:.2f}≥1.2 且 CPT样本≥{sample}，精选信号推荐"
    elif conf >= 1.2 and 15 <= sample < 25:
        level = "中信号"
        amount = "投0.5倍 (20元，组六5码复式)"
        reason = f"conf={conf:.2f}≥1.2 但样本偏少({sample})，半注试探"
    elif conf >= 3.0 and sample < 25:
        level = "弱信号（谨慎）"
        amount = "投0.5倍(20元) 或 观望"
        reason = f"高置信度({conf:.2f})但CPT样本仅{sample}，警惕过拟合风险"
    elif sample >= 15:
        level = "低信号"
        amount = "投0.5倍 (20元)"
        reason = "置信偏低，仅作娱乐性小注"
    else:
        level = "极低信号"
        amount = "不投"
        reason = f"CPT样本仅{sample}，信号不可靠，建议放弃"

    return {
        'level': level,
        'strategy': '组五/组六复式（5码或6码）',
        'amount': amount,
        'reason': reason,
    }


def format_prediction_text(result):
    """以文本格式输出预测结果"""
    latest_issue = result['latest_issue']
    latest_number = result['latest_number']
    next_issue = str(int(latest_issue) + 1)

    print()
    print("=" * 70)
    print("         排列三 v13.1 预测（多维度加权评分模型）")
    print("=" * 70)

    print(f"\n最新已开奖: {latest_issue} 期 [{latest_number}]")
    print(f"预测期号:   {next_issue} 期")

    print(f"\n{'-' * 40}")
    print("【基础预测】")
    print(f"{'-' * 40}")
    print(f"预测6码: {' '.join(result['predicted_6'])}")
    print(f"置信度:   {result['confidence']:.4f}")
    print(f"CPT样本:  {result['sample_count']} (双期模式)")
    print(f"熵值:     {result['entropy']:.4f} ({result['entropy_level']})")
    print(f"融合权重: v7={result['blend_weight']:.3f}")

    # 数字排名表
    print(f"\n{'数字':>4} | {'融合得分':>10} | {'排名':>6} | {'入选':>4}")
    print("-" * 40)
    pred6_set = set(result['predicted_6'])
    for i, (d, v) in enumerate(result['ranked'], 1):
        in_top6 = "Y" if d in pred6_set else ""
        print(f"  {d}   | {v:>10.4f} | {i:>4d} | {in_top6:>2s}")

    # 位置独胆推荐
    dan3 = result['dan_top3']
    print(f"\n{'-' * 40}")
    print("【独胆推荐（前3）】")
    print(f"{'-' * 40}")
    for i, (d, c) in enumerate(zip(dan3, result['dan_confidences']), 1):
        print(f"  {i}. 第{d}位胆码 (原始得分: {c:.4f})")

    # 组选5码推荐
    five_code = result['five_code_set']
    print(f"\n【组选5码复式】")
    print(f"  推荐5码: {sorted(five_code)}")
    print(f"  成本: 10元（每注2元×5码组合数C(5,2)=10）")
    print(f"  理由: {result['five_code_reasoning'][:80]}...")

    # 位置杀号
    print(f"\n{'-' * 40}")
    print("【位置杀号分析】")
    print(f"{'-' * 40}")
    for pos_name, nums in result['position_kill_info'].items():
        pos_name_cn = {'bai': '百位', 'shi': '十位', 'ge': '个位'}[pos_name]
        print(f"  {pos_name_cn}: 杀 {nums} ({len(nums)})")

    # 和值与跨度预测
    sum_pred = result['sum_prediction']
    print(f"\n{'-' * 40}")
    print("【和值与跨度预测】")
    print(f"{'-' * 40}")
    print(f"  回归中心: {sum_pred['regression_center']:.1f}")
    print(f"  MA(10):   {sum_pred['ma_value']:.1f}")
    print(f"  区间:     {sum_pred['prediction_interval']}")
    sus = result['suspension_range']
    print(f"  跨度范围: [{sus[0]}, {sus[1]}, {sus[2]}]")

    # 最近开奖
    print(f"\n{'-' * 40}")
    print("最近10期:")
    for r in result['recent_results'][-10:]:
        print(f"  {r['issue']}: {r['number']}")

    # 投注建议
    print(f"\n{'=' * 70}")
    print("  投注建议")
    print(f"{'=' * 70}")
    rec = generate_bet_recommendation(result)
    print(f"  置信等级: {rec['level']}")
    print(f"  建议策略: {rec['strategy']}")
    print(f"  建议金额: {rec['amount']}")
    print(f"  理由: {rec['reason']}")

    print()
    print("  [!] 排列三接近真随机，任何策略长期均为负期望")
    print(f"  [!] v13.1组六预估命中率: {result['zu_liu_rate']:.2f}%（理论随机16.67%）")
    expected_return = result['zu_liu_rate'] * 173 / 40
    print(f"  [!] 期望回报约 {expected_return:.1f}%（组六6码成本40元，中奖173元")
    print("  [!] 不建议长期大量投入，仅作为娱乐参考")
    print()


def format_prediction_json(result):
    """以JSON格式输出预测结果"""
    output = {
        'model_version': 'v13.1',
        'predicted_issue': str(int(result['latest_issue']) + 1),
        'latest_issue': result['latest_issue'],
        'latest_number': result['latest_number'],
        'predicted_6_nums': result['predicted_6'],
        'confidence': result['confidence'],
        'calibrated_confidence': result.get('calibrated_confidence', result['confidence']),
        'sample_count': result['sample_count'],
        'entropy': result['entropy'],
        'entropy_level': result['entropy_level'],
        'blend_weight': result['blend_weight'],
        'dan_top3': result['dan_top3'],
        'dan_confidences': result['dan_confidences'],
        'five_code_set': result['five_code_set'],
        'five_code_reasoning': result['five_code_reasoning'],
        'position_kill_info': result['position_kill_info'],
        'golden_10_direct': result['golden_10_direct'],
        'sum_prediction': result['sum_prediction'],
        'suspension_range': result['suspension_range'],
        'zu_liu_rate': result['zu_liu_rate'],
        'zu_san_rate': result['zu_san_rate'],
        'bet_recommendation': generate_bet_recommendation(result),
        'recent_results': result['recent_results'],
    }
    import json
    print(json.dumps(output, indent=2, ensure_ascii=False))


def format_prediction(filepath='pl3开奖历史.txt', warmup=None, output_format='text'):
    """格式化输出v13.1预测结果

    Args:
        filepath: 历史开奖数据文件路径
        warmup: CPT warmup期数
        output_format: 'text' 或 'json'
    """
    try:
        result = predict_next_from_text_file(filepath, warmup)
    except ValueError as e:
        print(f"错误: {e}")
        return

    if output_format == 'json':
        format_prediction_json(result)
    else:
        format_prediction_text(result)


if __name__ == '__main__':
    warmup = None
    output_format = 'text'
    filepath = 'pl3开奖历史.txt'

    i = 1
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg == '--warmup' and i + 1 < len(sys.argv):
            warmup = int(sys.argv[i + 1])
            i += 2
        elif arg in ('--json', '-j'):
            output_format = 'json'
            i += 1
        elif arg != '--warmup' and filepath == 'pl3开奖历史.txt':
            filepath = arg
            i += 1
        else:
            i += 1

    format_prediction(filepath, warmup, output_format)
