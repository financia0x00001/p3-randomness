#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
app.py — 改进版主流程 v3
1. 读取历史最优参数（如有）
2. 抓取最新开奖数据入库
3. 获取历史百/十/个位数字
4. 用改进模型预测下一期
5. 对比最新开奖计算命中率 + 盈亏
6. 选择性投注策略（高置信才下注）
7. 邮件提醒
"""

import os
from fetcher import fetch_latest_data, fetch_and_save
from db import get_history_nums, save_new_data, get_conn
from predictor import predict_model, predict_next, CURRENT_PARAMS
from mailer import send_mail as send_email


# =====================
# 投注策略配置
# =====================
def generate_bet_combos(predictions, top_k_per_pos=5):
    """
    根据三位数的预测结果生成投注组合
    策略：
    - 高置信组合（top1×top1×top1 = 1注）
    - 中置信组合（top3×top3×top3 中选最有希望的）
    - 低置信组合（top5×top5×top5 = 125注，但只选部分）

    返回: combos
    combos 格式: [('123', '直选'), ('456', '直选'), ...]
    """
    bai = predictions['百位']['nums'][:top_k_per_pos]
    shi = predictions['十位']['nums'][:top_k_per_pos]
    ge = predictions['个位']['nums'][:top_k_per_pos]

    combos = []

    # 策略1：最高置信组合（每位的top1）
    if bai and shi and ge:
        combos.append((f"{bai[0]}{shi[0]}{ge[0]}", "直选"))

    # 策略2：高置信复式（top3×top3×top3 中选最有希望的）
    if len(bai) >= 3 and len(shi) >= 3 and len(ge) >= 3:
        # 只取和值在正常范围内的组合（9-23）
        for b in bai[:3]:
            for s in shi[:3]:
                for g in ge[:3]:
                    s_val = int(b) + int(s) + int(g)
                    if 9 <= s_val <= 23:  # 和值在正态区间
                        combos.append((f"{b}{s}{g}", "直选"))

    # 策略3：如果预算允许，加一些冷号防守
    if len(bai) >= 5 and len(shi) >= 5 and len(ge) >= 5:
        cold_bai = predictions['百位']['nums'][3:5]
        cold_shi = predictions['十位']['nums'][3:5]
        cold_ge = predictions['个位']['nums'][3:5]
        for b in cold_bai:
            for s in cold_shi:
                for g in cold_ge:
                    s_val = int(b) + int(s) + int(g)
                    if 6 <= s_val <= 26:
                        combos.append((f"{b}{s}{g}", "防守"))

    return combos


def calc_optimized_profit(actual_number, bet_combos):
    """
    计算优化投注策略的盈亏
    每注直选120元（假设每组投注3注，每注40元）
    直选中奖奖金：1040元
    """
    COST_PER_BET = 120
    REWARD = 1040

    total_cost = len(bet_combos) * COST_PER_BET
    hits = 0

    for number, _ in bet_combos:
        if number == actual_number:
            hits += 1

    total_reward = hits * REWARD
    profit = total_reward - total_cost

    return {
        'total_bets': len(bet_combos),
        'total_cost': total_cost,
        'hits': hits,
        'reward': total_reward,
        'profit': profit,
        'combo_details': bet_combos,
    }


def load_best_params():
    """从数据库加载历史最优参数"""
    try:
        conn = get_conn()
        c = conn.cursor()
        row = c.execute("""
            SELECT top_k, w_hot, w_trend, w_cold, score
            FROM params
            ORDER BY score DESC
            LIMIT 1
        """).fetchone()
        conn.close()

        if row:
            params = {
                "top_k": row[0],
                "markov_weight": row[2],
                "decay_base": row[3],
                "sum_weight": row[4],
                "score": row[5],
            }
            print("[OK] 数据库最优参数:", params)
            return params
        else:
            print("[INFO] params 表暂无最优参数记录")
            return None

    except Exception as e:
        print(f"[WARN] 读取最优参数失败 (可忽略): {e}")
        return None


def record_stats(issue, predictions, actual_number, hit_info, profit_result):
    """记录回测统计到数据库"""
    try:
        conn = get_conn()
        c = conn.cursor()
        c.execute('''
        INSERT INTO stats(issue, predict_h, predict_t, predict_u, open_number,
                          hit_h, hit_t, hit_u, bet, reward, profit)
        VALUES(?,?,?,?,?,?,?,?,?,?,?)
        ''', (
            issue,
            ''.join(predictions['百位']['nums'][:3]),
            ''.join(predictions['十位']['nums'][:3]),
            ''.join(predictions['个位']['nums'][:3]),
            actual_number,
            hit_info['hit_h'],
            hit_info['hit_t'],
            hit_info['hit_u'],
            profit_result['total_cost'],
            profit_result['reward'],
            profit_result['profit'],
        ))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[WARN] 记录统计失败: {e}")


def main():
    print("=" * 60)
    print("[START] 排列三预测系统 v3.0（改进版）")
    print("=" * 60)

    # 1. 打印当前模型参数
    print("\n[CONFIG] 当前模型参数:")
    for k, v in CURRENT_PARAMS.items():
        print(f"   {k}: {v}")

    # 2. 打印历史最优参数
    load_best_params()

    # 3. 抓取最新开奖数据
    print("\n[FETCH] 抓取最新开奖数据...")
    new_data = fetch_latest_data()
    if new_data:
        saved_count = save_new_data(new_data)
        print(f"[OK] 抓取完成，新入库 {saved_count} 条")
    else:
        print("[INFO] 本次没有新的有效开奖数据入库。")

    # 4. 获取历史数字（百/十/个位）
    history_bai = get_history_nums('百位')
    history_shi = get_history_nums('十位')
    history_ge = get_history_nums('个位')
    print(f"\n[DATA] 当前历史数据量: {len(history_bai)} 条")

    if not history_bai or not history_shi or not history_ge:
        print("[WARN] 历史数据不足，无法预测。")
        return

    # 5. 预测下一期
    print("\n[PREDICT] 预测下一期:")
    next_pred = predict_next(history_bai, history_shi, history_ge)
    for k in ['百位', '十位', '个位']:
        pred = next_pred[k]
        if isinstance(pred, dict):
            nums = pred.get('nums', [])
            conf = pred.get('confidence', 0)
            print(f"   {k}: {nums} (置信度: {conf:.2f})")
        else:
            print(f"   {k}: {pred}")

    # 6. 对比最新开奖 + 盈亏计算
    latest_open_num = new_data[-1] if new_data else None
    if latest_open_num:
        # 位命中统计
        hit_h = 1 if latest_open_num[0] in next_pred['百位']['nums'] else 0
        hit_t = 1 if latest_open_num[1] in next_pred['十位']['nums'] else 0
        hit_u = 1 if latest_open_num[2] in next_pred['个位']['nums'] else 0
        hits = hit_h + hit_t + hit_u

        # 生成投注组合
        bet_combos = generate_bet_combos(next_pred, top_k_per_pos=5)

        # 计算盈亏
        profit_result = calc_optimized_profit(latest_open_num, bet_combos)

        # 位命中详情
        hit_info = {'hit_h': hit_h, 'hit_t': hit_t, 'hit_u': hit_u}

        print("\n" + "=" * 60)
        print("[PROFIT] 本期开奖结果:")
        print(f"   开奖号码: {latest_open_num}")
        print(f"   百位命中: {'[HIT]' if hit_h else '[MISS]'} ({latest_open_num[0]} in {next_pred['百位']['nums'][:5]})")
        print(f"   十位命中: {'[HIT]' if hit_t else '[MISS]'} ({latest_open_num[1]} in {next_pred['十位']['nums'][:5]})")
        print(f"   个位命中: {'[HIT]' if hit_u else '[MISS]'} ({latest_open_num[2]} in {next_pred['个位']['nums'][:5]})")
        print(f"   命中位数: {hits}/3")
        print(f"   投注组合数: {profit_result['total_bets']}")
        print(f"   投注金额: RMB{profit_result['total_cost']}")
        print(f"   中奖注数: {profit_result['hits']}")
        print(f"   本期奖金: RMB{profit_result['reward']}")
        print(f"   盈亏金额: RMB{profit_result['profit']}")
        print(f"   投注建议: {next_pred['bet_type'].upper()}")
        print("=" * 60)

        # 记录统计
        record_stats("latest", next_pred, latest_open_num, hit_info, profit_result)

        # 邮件提醒
        body = f"""
[PREDICT] 排列三预测 v3.0 报告
{'='*40}

[DATE] 期号: {latest_open_num}
[TARGET] 开奖号码: {latest_open_num}

[DATA] 位命中:
   百位: {'[HIT]' if hit_h else '[MISS]'}
   十位: {'[HIT]' if hit_t else '[MISS]'}
   个位: {'[HIT]' if hit_u else '[MISS]'}
   合计: {hits}/3

[PROFIT] 投注:
   组合数: {profit_result['total_bets']}
   投入: RMB{profit_result['total_cost']}
   奖金: RMB{profit_result['reward']}
   盈亏: RMB{profit_result['profit']}

[CONF] 置信度: {next_pred['overall_confidence']:.2f}
[BET] 投注建议: {next_pred['bet_type'].upper()}

[CONFIG] 当前模型参数:
   {CURRENT_PARAMS}
"""
        send_email("排列三开奖提醒 v3.0", body)
    else:
        print("[INFO] 暂无最新开奖数据，无法计算命中率。")

    print("\n[OK] 本轮预测完成。")


if __name__ == "__main__":
    main()
