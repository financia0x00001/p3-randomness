# train_models.py
import random
from db import get_history_all, get_conn
from predictor import predict_model

BET_COST = 432
FULL_REWARD = 1040

# -----------------------------
# 盈亏计算（修复逻辑：仅三位全中才有奖金）
# -----------------------------
def calc_profit(hit):
    reward = FULL_REWARD if hit == 3 else 0
    return reward - BET_COST

# -----------------------------
# 参数保存
# -----------------------------
def save_best_params(params, score):
    conn = get_conn()
    c = conn.cursor()

    c.execute("""
        INSERT INTO params(w50,w100,w300,w_trend,w_cold,top_k,score)
        VALUES(?,?,?,?,?,?,?)
    """, (
        params['w50'],
        params['w100'],
        params['w300'],
        params['w_trend'],
        params['w_cold'],
        params['top_k'],
        score
    ))

    conn.commit()
    conn.close()

# -----------------------------
# 单次回测
# -----------------------------
def backtest(history, params):
    total_profit = 0
    start = 300  # 用前300条数据做初始热/冷号计算

    for i in range(start, len(history) - 1):
        past = history[:i]
        open_num = history[i]

        bai = [x[0] for x in past]
        shi = [x[1] for x in past]
        ge  = [x[2] for x in past]

        pred_b = predict_model(bai, pos='百', top_k=params['top_k'])
        pred_s = predict_model(shi, pos='十', top_k=params['top_k'])
        pred_g = predict_model(ge, pos='个', top_k=params['top_k'])

        hit = 0
        if open_num[0] in pred_b: hit += 1
        if open_num[1] in pred_s: hit += 1
        if open_num[2] in pred_g: hit += 1

        total_profit += calc_profit(hit)

    return total_profit

# -----------------------------
# 参数搜索
# -----------------------------
def random_params():
    return {
        'w50': round(random.uniform(0.3,1.0),2),
        'w100': round(random.uniform(0.3,1.0),2),
        'w300': round(random.uniform(0.3,1.0),2),
        'w_trend': round(random.uniform(0.2,1.0),2),
        'w_cold': round(random.uniform(0.1,0.6),2),
        'top_k': random.randint(5,8)
    }

def main():
    history = get_history_all()
    if len(history) < 500:
        print("[WARN] 历史数据不足，无法训练")
        return

    best_profit = -999999
    best_params = None

    for i in range(30):   # 搜索30组参数
        params = random_params()
        profit = backtest(history, params)

        print(f"[SEARCH] 第{i+1}组参数 {params} => 收益 {profit:.0f}")

        if profit > best_profit:
            best_profit = profit
            best_params = params

    print("\n[BEST] 最优参数:", best_params)
    print("[PROFIT] 最大收益:", int(best_profit))

    save_best_params(best_params, best_profit)
    print("[OK] 参数已写入数据库")

if __name__ == "__main__":
    main()
