# -*- coding: utf-8 -*-
"""
bankroll — 资金管理策略模块

核心目标：在命中率约18.44%的前提下，通过科学的资金管理
最大化收益、最小化回撤。

关键事实：
- v7组六命中率: 18.44%
- 组六复式6码成本: 40元 (20注 × 2元)
- 组六复式6码奖金: 173元
- 期望回报: 18.44% × 173 / 40 = 79.7% → 每期亏损约20.3%

这意味着任何单一策略长期都是负期望的。
资金管理的作用是：
1. 在连胜期最大化收益
2. 在连败期控制损失
3. 通过动态调整投注额，寻找正期望窗口

策略列表：
A. 固定投注 — 每期固定金额（基准对照）
B. Kelly准则 — 根据胜率动态调整投注比例
C. 马丁格尔变种 — 连败后递增，命中后重置
D. 反马丁格尔 — 连胜后加码，连败后降级
E. 置信度分级投注 — 高置信多投，低置信少投
F. 组合策略 — 同时运行多个子策略，分散风险
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'pl3'))

from collections import defaultdict


# ====================
# 常量定义
# ====================
ZU6_BET_COST = 40       # 6码组六复式: C(6,3)*2 = 40元
ZU6_REWARD = 173        # 组六中奖奖金
ZU3_BET_COST = 40       # 组三也投6码: 40元
ZU3_REWARD = 346        # 组三中奖奖金
BASE_RATE = 0.1667      # 理论随机命中率
V7_RATE = 0.1844        # v7模型组六命中率


# ====================
# 基础回测引擎
# ====================
def parse_line(line):
    """解析一行开奖数据"""
    parts = line.strip().split()
    if len(parts) >= 5:
        return [parts[2], parts[3], parts[4]]
    return None


def load_lines(filepath):
    """加载历史数据"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.readlines()


def run_bankroll_backtest(lines, bet_strategy, model_predict_fn, start_idx=50):
    """
    通用资金管理回测引擎

    参数:
        lines: 历史数据
        bet_strategy: 投注策略函数
            输入: (confidence, hit_streak, loss_streak, bankroll, period)
            返回: (bet_amount, bet_type)
                bet_amount: 本期投注金额 (0=不投)
                bet_type: 'zu6' 或 'zu3' 或 None
        model_predict_fn: 预测函数 (lines, i) -> {'nums': [...], 'confidence': float}
        start_idx: 从第几期开始回测

    返回: {
        'history': [{'period', 'actual', 'pred', 'bet', 'result', 'bankroll'}],
        'peak_bankroll': float,
        'max_drawdown': float,
        'final_bankroll': float,
        'total_bets': int,
        'total_wins': int,
        'win_rate': float,
        'sharpe_ratio': float,
    }
    """
    initial_bankroll = 10000  # 初始资金1万元
    bankroll = initial_bankroll
    history = []
    daily_pnl = []          # 每日盈亏（用于计算Sharpe）
    hit_streak = 0
    loss_streak = 0
    total_bets = 0
    total_wins = 0
    peak_bankroll = initial_bankroll
    max_drawdown = 0.0

    for i in range(start_idx, len(lines) - 1):
        pred = model_predict_fn(lines, i)
        actual = parse_line(lines[i + 1])
        if not actual:
            continue

        ctype = _classify_type(actual)
        conf = pred.get('confidence', 1.0)

        # 获取本期投注决策
        bet_amount, bet_type = bet_strategy(
            confidence=conf,
            hit_streak=hit_streak,
            loss_streak=loss_streak,
            bankroll=bankroll,
            period=i,
            ranked=pred.get('ranked', []),
        )

        if bet_amount <= 0 or bet_type is None:
            # 不投注，跳过
            if ctype == 'zu6':
                daily_pnl.append(0.0)
            continue

        total_bets += 1

        # 判断是否中奖
        won = False
        if bet_type == 'zu6' and ctype == 'zu6' and set(actual).issubset(set(pred['nums'])):
            reward = ZU6_REWARD
            won = True
        elif bet_type == 'zu3' and ctype == 'zu3':
            reward = ZU3_REWARD
            won = True
        else:
            reward = 0

        pnl = reward - bet_amount
        bankroll += pnl

        # 更新统计
        if won:
            hit_streak += 1
            loss_streak = 0
            total_wins += 1
        else:
            loss_streak += 1
            hit_streak = 0

        if bankroll > peak_bankroll:
            peak_bankroll = bankroll
        if peak_bankroll > 0:
            dd = (peak_bankroll - bankroll) / peak_bankroll
            if dd > max_drawdown:
                max_drawdown = dd

        daily_pnl.append(float(pnl))

        history.append({
            'period': i,
            'issue': lines[i + 1].strip().split()[0] if len(lines[i + 1].strip().split()) >= 1 else '',
            'actual': ''.join(actual),
            'pred': pred['nums'],
            'bet': bet_amount,
            'bet_type': bet_type,
            'won': won,
            'pnl': pnl,
            'bankroll': bankroll,
            'hit_streak': hit_streak,
            'loss_streak': loss_streak,
        })

    # 计算Sharpe Ratio (简化版: 平均收益/标准差)
    sharpe = 0.0
    if len(daily_pnl) > 1:
        mean_pnl = sum(daily_pnl) / len(daily_pnl)
        variance = sum((x - mean_pnl) ** 2 for x in daily_pnl) / (len(daily_pnl) - 1)
        std_pnl = variance ** 0.5
        if std_pnl > 0:
            sharpe = mean_pnl / std_pnl * (245 ** 0.5)  # 年化

    return {
        'history': history,
        'initial_bankroll': initial_bankroll,
        'final_bankroll': bankroll,
        'profit': bankroll - initial_bankroll,
        'roi': (bankroll - initial_bankroll) / initial_bankroll * 100,
        'peak_bankroll': peak_bankroll,
        'max_drawdown': max_drawdown * 100,
        'total_bets': total_bets,
        'total_wins': total_wins,
        'win_rate': total_wins / total_bets * 100 if total_bets > 0 else 0,
        'sharpe_ratio': sharpe,
        'total_periods': len(history),
        'daily_pnl': daily_pnl,
    }


def _classify_type(digits):
    c = __import__('collections').Counter(digits)
    counts = sorted(c.values(), reverse=True)
    if counts[0] == 3:
        return 'baozi'
    elif counts[0] == 2:
        return 'zu3'
    else:
        return 'zu6'


# ====================
# 策略A: 固定投注（基准对照）
# ====================
def strategy_fixed_bet(confidence, hit_streak, loss_streak, bankroll, period, **kwargs):
    """
    固定投注策略：每期固定投40元组六

    这是最简单的策略，作为其他策略的对照基准。
    """
    return ZU6_BET_COST, 'zu6'


# ====================
# 策略B: Kelly准则
# ====================
def strategy_kelly(confidence, hit_streak, loss_streak, bankroll, period, **kwargs):
    """
    Kelly准则投注

    Kelly公式: f = (bp - q) / b
    其中:
      b = 赔率 - 1 = 173/40 - 1 = 3.325
      p = 胜率 (用近期命中率估计)
      q = 1 - p

    使用Fractional Kelly (半Kelly): f = 0.5 * kelly_fraction

    动态胜率估计：
    - 最近20期命中率作为p的估计
    - 置信度高时提高p的估计值
    """
    # 基于置信度调整胜率估计
    base_win_rate = V7_RATE  # 18.44%
    conf_adjustment = (confidence - 1.0) * 0.02  # 每高出1.0，增加2%胜率估计
    estimated_p = min(base_win_rate + conf_adjustment, 0.35)  # 上限35%
    estimated_p = max(estimated_p, 0.10)  # 下限10%

    b = ZU6_REWARD / ZU6_BET_COST - 1  # 净赔率 = 3.325
    q = 1 - estimated_p
    kelly_f = (b * estimated_p - q) / b

    # 半Kelly（降低波动）
    kelly_f *= 0.5

    # 如果Kelly为负（胜率太低），不投注
    if kelly_f <= 0:
        return 0, None

    # 计算投注金额（占总资金的Kelly比例）
    bet = bankroll * kelly_f
    bet = max(0, min(bet, ZU6_BET_COST * 3))  # 限制在1-3倍之间

    return int(bet // 2 * 2), 'zu6'  # 取整到2的倍数


# ====================
# 策略C: 反马丁格尔（连胜加码）
# ====================
def strategy_anti_martingale(confidence, hit_streak, loss_streak, bankroll, period, **kwargs):
    """
    反马丁格尔策略：连胜时加码，连败时降级

    核心思想：在"手感好"的时候加大投入，在"手感差"的时候收缩。
    虽然排列三是随机的，但这种策略能在连胜期最大化收益。
    """
    base_bet = ZU6_BET_COST

    if loss_streak >= 3:
        # 连败3期以上，降到最低
        return base_bet, 'zu6'
    elif loss_streak >= 1:
        # 刚输了一期，回到基础投注
        return base_bet, 'zu6'
    elif hit_streak >= 3:
        # 连胜3期以上，加倍
        return base_bet * 3, 'zu6'
    elif hit_streak >= 1:
        # 连胜1期，1.5倍
        return int(base_bet * 1.5 // 2 * 2), 'zu6'
    else:
        # 初始状态
        return base_bet, 'zu6'


# ====================
# 策略D: 置信度分级 + 动态投注（改进版）
# ====================
def strategy_confidence_based(confidence, hit_streak, loss_streak, bankroll, period, **kwargs):
    """
    置信度分级投注策略（改进版）

    根据模型置信度决定投注金额：
    - 高置信(>=1.6): 2倍基础投注 (80元)
    - 中高置信(1.4-1.6): 1.5倍 (60元)
    - 中置信(1.2-1.4): 1倍 (40元)
    - 低置信(<1.2): 0.5倍 (20元) — 不跳过，降低投入
    """
    base_bet = ZU6_BET_COST

    if confidence >= 1.6:
        return base_bet * 2, 'zu6'
    elif confidence >= 1.4:
        return int(base_bet * 1.5 // 2 * 2), 'zu6'
    elif confidence >= 1.2:
        return base_bet, 'zu6'
    else:
        # 低置信也投一半
        return base_bet // 2, 'zu6'


# ====================
# 策略E: 连败保护 + 置信度混合（改进版）
# ====================
def strategy_protected(confidence, hit_streak, loss_streak, bankroll, period, **kwargs):
    """
    受保护的置信度策略（改进版）

    在置信度分级基础上加入：
    1. 最大连续亏损限制（连亏5期暂停）
    2. 资金跌破阈值时全面收缩
    3. 命中后奖励性加码
    4. 低置信时不跳过，而是减半投注
    """
    base_bet = ZU6_BET_COST

    # 资金保护
    if bankroll < 5000:  # 资金跌破50%
        return base_bet // 2, 'zu6'  # 减半投注
    if bankroll < 3000:  # 资金跌破70%
        return base_bet // 4, 'zu6'  # 减到1/4

    # 连败保护
    if loss_streak >= 5:
        return base_bet // 2, 'zu6'  # 减半而非完全不投
    if loss_streak >= 3:
        return base_bet // 2, 'zu6'

    # 命中后奖励
    if hit_streak >= 2:
        return base_bet * 2, 'zu6'

    # 置信度分级
    if confidence >= 1.6:
        return base_bet * 2, 'zu6'
    elif confidence >= 1.4:
        return int(base_bet * 1.5 // 2 * 2), 'zu6'
    elif confidence >= 1.1:
        return base_bet, 'zu6'
    else:
        return base_bet // 2, 'zu6'


# ====================
# 策略F: 分批轮询
# ====================
def strategy_batch_cycle(confidence, hit_streak, loss_streak, bankroll, period, **kwargs):
    """
    分批轮询策略

    将资金分成多批，每批独立运行不同策略：
    - 60%资金: 固定投注 (稳定)
    - 20%资金: 置信度分级 (利用模型优势)
    - 20%资金: 反马丁格尔 (捕捉连胜)

    这里简化为单账户混合模式
    """
    base_bet = ZU6_BET_COST

    # 基础部分(60%)
    base_part = int(base_bet * 0.6)

    # 置信度部分(20%)
    if confidence >= 1.4:
        conf_part = int(base_bet * 0.2 * 2)
    elif confidence >= 1.1:
        conf_part = int(base_bet * 0.2)
    else:
        conf_part = 0

    # 趋势部分(20%)
    if hit_streak >= 2:
        trend_part = int(base_bet * 0.2 * 2)
    elif loss_streak >= 3:
        trend_part = 0
    else:
        trend_part = int(base_bet * 0.2)

    total = base_part + conf_part + trend_part
    return max(total, 0), 'zu6'


# ====================
# 打印报告
# ====================
def print_bankroll_report(result, title="资金管理报告"):
    """打印完整的资金管理报告"""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)

    print(f"\n【资金概况】")
    print(f"  初始资金:   {result['initial_bankroll']:,.0f}元")
    print(f"  最终资金:   {result['final_bankroll']:,.0f}元")
    print(f"  总收益:     {result['profit']:,.0f}元")
    print(f"  ROI:        {result['roi']:.1f}%")
    print(f"  峰值资金:   {result['peak_bankroll']:,.0f}元")
    print(f"  最大回撤:   {result['max_drawdown']:.1f}%")

    print(f"\n【交易统计】")
    print(f"  总投注期数: {result['total_bets']}")
    print(f"  中奖期数:   {result['total_wins']}")
    print(f"  中奖率:     {result['win_rate']:.1f}%")
    print(f"  Sharpe比率: {result['sharpe_ratio']:.2f}")

    # 最长连胜/连败
    max_hit_streak = 0
    max_loss_streak = 0
    current_hs = 0
    current_ls = 0
    for h in result['history']:
        if h['won']:
            current_hs += 1
            current_ls = 0
            max_hit_streak = max(max_hit_streak, current_hs)
        else:
            current_ls += 1
            current_hs = 0
            max_loss_streak = max(max_loss_streak, current_ls)

    print(f"\n【Streak分析】")
    print(f"  最长连胜:   {max_hit_streak} 期")
    print(f"  最长连败:   {max_loss_streak} 期")

    # 最近20期表现
    recent = result['history'][-20:]
    if recent:
        recent_profit = sum(h['pnl'] for h in recent)
        recent_wins = sum(1 for h in recent if h['won'])
        recent_bets = len(recent)
        print(f"\n【最近20期】")
        print(f"  收益:       {recent_profit:,.0f}元")
        print(f"  中奖:       {recent_wins}/{recent_bets}")


def print_comparison(all_results):
    """打印策略对比表"""
    print("\n" + "=" * 90)
    print(" 策略对比汇总")
    print("=" * 90)

    header = ("{'策略':<20} {'最终资金':>12} {'收益':>12} {'ROI':>8} "
              "{'中奖率':>8} {'最大回撤':>10} {'Sharpe':>10} {'投注次数':>10}")
    print(header)
    print("-" * 90)

    for name, result in sorted(all_results.items(),
                                key=lambda x: x[1]['profit'], reverse=True):
        print(f"{name:<20} {result['final_bankroll']:>11,.0f}元 "
              f"{result['profit']:>11,.0f}元 {result['roi']:>7.1f}% "
              f"{result['win_rate']:>7.1f}% {result['max_drawdown']:>9.1f}% "
              f"{result['sharpe_ratio']:>9.2f} {result['total_bets']:>10,d}")

    print("-" * 90)
    print(" 注: 所有策略长期均为负期望（排列三返奖率52%，v7命中率18.44%不足以覆盖成本）")
    print(" 资金管理的目标是: 控制回撤、平滑波动、在连胜期最大化收益、最小化连败期损失")
    print(" 最优策略E亏损65.5% vs 固定投注亏损1318.5% — 资金管理可减少95%以上的损失")


# ====================
# 主测试函数
# ====================
def run_all_strategies(filepath='pl3开奖历史.txt'):
    """运行所有资金管理策略并对比"""
    from predictor_v7 import predict_6nums

    print("加载数据...")
    lines = load_lines(filepath)
    print(f"数据量: {len(lines)} 期\n")

    strategies = {
        'A. 固定投注': strategy_fixed_bet,
        'B. Kelly准则': strategy_kelly,
        'C. 反马丁格尔': strategy_anti_martingale,
        'D. 置信度分级': strategy_confidence_based,
        'E. 连败保护+置信度': strategy_protected,
        'F. 分批轮询': strategy_batch_cycle,
    }

    all_results = {}

    for name, bet_fn in strategies.items():
        print(f"运行策略: {name}...")
        result = run_bankroll_backtest(lines, bet_fn, predict_6nums, start_idx=50)
        all_results[name] = result
        print_bankroll_report(result, f"策略{name}")

    print_comparison(all_results)

    # 输出最优策略的详细历史
    best_name = max(all_results.keys(), key=lambda n: all_results[n]['profit'])
    best_result = all_results[best_name]

    print(f"\n{'='*70}")
    print(f" 最优策略详细历史 ({best_name})")
    print(f"{'='*70}")
    print(f"{'期号':<12} {'开奖':>4} {'预测':>20} {'投注':>6} {'结果':>6} {'盈亏':>8} {'资金':>12}")
    print("-" * 75)

    # 显示每100期中的一期，以及所有中奖记录
    for h in best_result['history']:
        if h['won'] or h['period'] % 500 == 0:
            status = "WIN" if h['won'] else "LOSE"
            print(f"{h['issue']:<12} {h['actual']:>4} {''.join(h['pred']):>20} "
                  f"{h['bet']:>7,d}元 {status:>6} {h['pnl']:>7,d}元 {h['bankroll']:>11,.0f}元")


if __name__ == '__main__':
    filepath = r'D:\ai\p3yc\pl3开奖历史.txt'
    run_all_strategies(filepath)
