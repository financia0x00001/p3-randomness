# tuner.py — 改进版：针对新预测模型的多维度回测调参
import itertools
import db
from predictor import predict_model

# =====================
# 搜索空间定义
# =====================

# 基础参数
TOP_K_LIST = [4, 5, 6, 7, 8]
RECENT_N_LIST = [30, 50, 80]

# 马尔可夫相关
MARKOV_WINDOW_LIST = [5, 10, 15, 20]
MARKOV_WEIGHT_LIST = [0.1, 0.2, 0.3, 0.4, 0.5]

# 贝叶斯衰减
DECAY_BASE_LIST = [0.90, 0.93, 0.95, 0.97, 0.99]

# 冷热切换
HOT_THRESHOLD_LIST = [1.3, 1.5, 1.8]
COLD_THRESHOLD_LIST = [0.2, 0.3, 0.4]
SWITCH_SENSITIVITY_LIST = [0.3, 0.5, 0.7]

# 和值偏好
SUM_WEIGHT_LIST = [0.1, 0.15, 0.2]


def tune(history):
    """
    对改进模型进行网格搜索调参
    由于搜索空间较大，采用分层策略：
    第1层：快速筛选关键参数（markov_weight, decay_base）
    第2层：在最优区域精细搜索
    """
    print("[TUNE] 开始调参...")
    print(f"   历史数据量: {len(history)} 期")

    # 第一层：快速扫描关键参数
    best = None
    combos = list(itertools.product(
        MARKOV_WEIGHT_LIST,
        DECAY_BASE_LIST,
        SUM_WEIGHT_LIST,
    ))
    print(f"   第一层搜索空间: {len(combos)} 组")

    for mw, db_val, sw in combos:
        # 临时设置参数
        import predictor
        old_params = dict(predictor.CURRENT_PARAMS)
        predictor.CURRENT_PARAMS['markov_weight'] = mw
        predictor.CURRENT_PARAMS['decay_base'] = db_val
        predictor.CURRENT_PARAMS['sum_weight'] = sw

        score = backtest(history)

        # 恢复原始参数
        predictor.CURRENT_PARAMS.update(old_params)

        if not best or score > best['score']:
            best = dict(
                markov_weight=mw,
                decay_base=db_val,
                sum_weight=sw,
                score=score,
            )

    print(f"   [OK] 第一层最优: {best}")

    # 第二层：在最优值附近精细搜索
    print("   [SEARCH] 第二层精细搜索...")
    best['top_k'] = None
    best['hot_threshold'] = None
    best['switch_sensitivity'] = None

    fine_mw = _fine_range(best['markov_weight'], 0.1, 0.1)
    fine_db = _fine_range(best['decay_base'], 0.02, 0.02)
    fine_sw = _fine_range(best['sum_weight'], 0.05, 0.05)

    for mw in fine_mw:
        for db_val in fine_db:
            for sw in fine_sw:
                for top_k in TOP_K_LIST[:3]:  # 只试前3个
                    import predictor
                    old_params = dict(predictor.CURRENT_PARAMS)
                    predictor.CURRENT_PARAMS['markov_weight'] = mw
                    predictor.CURRENT_PARAMS['decay_base'] = db_val
                    predictor.CURRENT_PARAMS['sum_weight'] = sw
                    predictor.CURRENT_PARAMS['top_k'] = top_k

                    score = backtest(history)

                    predictor.CURRENT_PARAMS.update(old_params)

                    candidate = dict(
                        markov_weight=mw,
                        decay_base=db_val,
                        sum_weight=sw,
                        top_k=top_k,
                        score=score,
                    )

                    if not best or score > best['score']:
                        best = candidate

    # 第三层：尝试冷热切换参数
    print("   [STATE]  第三层：冷热切换参数优化...")
    for hs in SWITCH_SENSITIVITY_LIST:
        for ht in HOT_THRESHOLD_LIST:
            import predictor
            old_params = dict(predictor.CURRENT_PARAMS)
            predictor.CURRENT_PARAMS['markov_weight'] = best['markov_weight']
            predictor.CURRENT_PARAMS['decay_base'] = best['decay_base']
            predictor.CURRENT_PARAMS['sum_weight'] = best['sum_weight']
            predictor.CURRENT_PARAMS['top_k'] = best['top_k']
            predictor.CURRENT_PARAMS['switch_sensitivity'] = hs
            predictor.CURRENT_PARAMS['hot_threshold'] = ht

            score = backtest(history)

            predictor.CURRENT_PARAMS.update(old_params)

            if score > best['score']:
                best['switch_sensitivity'] = hs
                best['hot_threshold'] = ht
                best['score'] = score

    # 保存最终结果
    save(best)
    print("\n[BEST] 最终最优参数:", best)
    return best


def _fine_range(center, step, count=3):
    """生成中心值附近的精细范围"""
    result = []
    start = center - step * (count // 2)
    for i in range(count):
        val = round(center + (i - count // 2) * step, 2)
        # 边界处理
        if 0 < val < 1.01:
            result.append(val)
    if not result:
        result = [center]
    return result


def backtest(history):
    """
    滚动回测：从第100期开始，逐期预测并统计命中率
    返回：三位合计的命中率（hit/total）
    """
    hit = 0
    total = 0

    for i in range(100, len(history) - 1):
        train = history[:i]
        target = history[i]

        for pos in range(3):
            nums = [x[pos] for x in train]
            preds = predict_model(nums, pos=['百', '十', '个'][pos])
            if target[pos] in preds:
                hit += 1
            total += 1

    return round(hit / total, 4) if total else 0


def save(best):
    """保存最优参数到数据库"""
    conn = db.get_conn()
    c = conn.cursor()
    c.execute('''
    INSERT INTO params(top_k, recent_n, w_hot, w_trend, w_cold, score)
    VALUES(?,?,?,?,?,?)
    ''', (
        best.get('top_k', 6),
        50,  # 兼容旧表结构
        best.get('markov_weight', 0.3),
        best.get('decay_base', 0.95),
        best.get('sum_weight', 0.15),
        best['score'],
    ))
    conn.commit()
    conn.close()


if __name__ == "__main__":
    history = db.get_history_all()
    if len(history) < 200:
        print("[WARN] 历史数据不足，无法调参")
    else:
        tune(history)
