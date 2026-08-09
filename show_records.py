# -*- coding: utf-8 -*-
"""展示全部预测记录(含置信度)与盈亏明细"""
from pl3.tracker import get_conn

conn = get_conn()
cur = conn.cursor()

def line():
    print('-' * 120)

# ============ 1. 全部预测记录 ============
print('=' * 120)
print('【全部预测记录（含置信度）】')
print('=' * 120)
hdr = f"{'ID':>4} {'期号':>8} {'6码':>22} {'置信度':>8} {'组六率':>7} {'建议金额':>8} {'模型':>6}"
print(hdr)
line()
cur.execute(
    'SELECT id, issue, nums, confidence, group_six_rate, bet_amount, model_version '
    'FROM prediction_log ORDER BY issue'
)
rows = cur.fetchall()
for r in rows:
    six = r[2] if r[2] else 'N/A'
    conf = f"{r[3]:.4f}" if r[3] is not None else '  N/A'
    g6 = f"{r[4]:.4f}" if r[4] is not None else '  N/A'
    amt = f"{r[5]:.0f}" if r[5] is not None else '  N/A'
    print(f"{r[0]:>4} {r[1]:>8} {six:>22} {conf:>8} {g6:>7} {amt:>8} {r[6] or '':>6}")

# ============ 2. 实际执行 + 盈亏明细 ============
print()
print('=' * 120)
print('【实际执行与盈亏明细】')
print('=' * 120)
hdr = f"{'期号':>8} {'实际投注':>8} {'开奖号':>8} {'命中状态':>16} {'盈亏':>8} {'跟随':>6}"
print(hdr)
line()
cur.execute(
    'SELECT issue, actual_bet, actual_number, hit_result, profit, followed_recommendation '
    'FROM actual_log ORDER BY issue'
)
rows = cur.fetchall()
total_bet = 0
total_reward = 0
total_profit = 0
hit_count = 0
for r in rows:
    p = r[4] if r[4] is not None else 0
    bet = r[1] if r[1] is not None else 0
    total_bet += bet
    total_profit += p
    hit = r[3] if r[3] else '-'
    # 判断是否命中：排除 未命中/未中/miss，命中 或 hit 才算
    hs = str(hit)
    is_hit = not any(x in hs for x in ['未命中', '未中', 'miss']) and \
             any(x in hs for x in ['命中', 'hit', '中奖'])
    if is_hit:
        hit_count += 1
        total_reward += 173
    actual = f"{r[2]:>8}" if r[2] else f"{'-':>8}"
    print(f"{r[0]:>8} {bet:>8.0f} {actual} {hit:>16} {p:>8.0f} {r[5]:>6}")

# ============ 3. Bankroll 流水 ============
print()
print('=' * 120)
print('【资金流水 (Bankroll)】')
print('=' * 120)
hdr = f"{'期号':>8} {'类型':>8} {'金额':>8} {'余额':>8} {'说明':>24}"
print(hdr)
line()
cur.execute(
    'SELECT issue, transaction_type, amount, balance, description '
    'FROM bankroll ORDER BY id'
)
rows = cur.fetchall()
for r in rows:
    desc = (r[4] or '')[:24]
    print(f"{r[0] or '-':>8} {r[1]:>8} {r[2]:>8.0f} {r[3]:>8.0f} {desc:>24}")

# ============ 4. 汇总统计 ============
# 注意: actual_log.profit 字段已含奖金冲抵 (profit = 奖金 - 投注)，即实际净盈亏
print()
print('=' * 120)
print('【汇总统计】')
n_exec = cur.execute('SELECT COUNT(*) FROM actual_log').fetchone()[0]
print(f"投注笔数:    {n_exec}")
print(f"命中次数:    {hit_count}")
print(f"命中率:      {hit_count/max(n_exec,1)*100:.1f}%")
print(f"总投注额:    {total_bet:>5.0f} 元")
print(f"总奖金:      {total_reward:>5.0f} 元")
print(f"总盈亏:      {total_profit:>5.0f} 元")
print(f"净盈亏:      {total_reward - total_bet:>5.0f} 元")
print(f"(profit字段已含奖金, 总盈亏 {total_profit:.0f} = 奖金 {total_reward:.0f} - 投注 {total_bet:.0f})")
last_bal = cur.execute('SELECT balance FROM bankroll ORDER BY id DESC LIMIT 1').fetchone()[0]
print(f"Bankroll余额: {last_bal:.0f} 元")
deposits = cur.execute("SELECT COALESCE(SUM(amount),0) FROM bankroll WHERE transaction_type='deposit'").fetchone()[0]
print(f"验证: 本金 {deposits:.0f} + 盈亏 {total_profit:.0f} = {deposits + total_profit:.0f} == 余额 {last_bal:.0f} "
      f"{'✓一致' if abs(deposits + total_profit - last_bal) < 0.01 else '✗不一致'}")
conn.close()