#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tracker.py — 长期预测-执行追踪系统

记录每次预测的建议 vs 用户的实际操作，形成完整的决策-执行-反馈闭环。

数据表：
  prediction_log — 预测记录（建议）
  actual_log     — 实际执行记录（用户操作）
  bankroll       — 资金流水
"""

import sqlite3
from pathlib import Path
from datetime import datetime

import requests

BASE_DIR = Path(__file__).parent
DB_FILE = BASE_DIR / "tracker.db"
HISTORY_TXT = BASE_DIR.parent / "pl3开奖历史.txt"

URL_17500 = "https://data.17500.cn/pl3_asc.txt"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/116.0 Safari/537.36"
}


def get_conn():
    return sqlite3.connect(DB_FILE)


def init_db():
    """初始化追踪数据库"""
    conn = get_conn()
    c = conn.cursor()

    # 预测记录表（系统建议）
    c.execute("""
    CREATE TABLE IF NOT EXISTS prediction_log(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        issue TEXT UNIQUE,              -- 期号
        predict_date TEXT,              -- 预测日期
        nums TEXT,                      -- 预测数字（逗号分隔）
        confidence REAL,                -- 置信度
        group_six_rate REAL,            -- 组六预估命中率
        group_three_rate REAL,          -- 组三预估命中率
        bet_recommendation TEXT,         -- 投注建议（如"投1倍"、"不投"）
        bet_amount REAL DEFAULT 0,      -- 建议投注金额
        model_version TEXT DEFAULT 'v7',-- 模型版本
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    )""")

    # 实际执行记录表（用户操作）
    c.execute("""
    CREATE TABLE IF NOT EXISTS actual_log(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        prediction_id INTEGER,          -- 关联预测记录
        issue TEXT,                     -- 期号
        actual_bet REAL DEFAULT 0,      -- 实际投注金额
        followed_recommendation INTEGER DEFAULT 0, -- 是否跟随建议（0否 1是）
        user_note TEXT,                 -- 用户备注
        actual_number TEXT,             -- 开奖号码（开奖后填写）
        hit_result TEXT,                -- 命中结果
        reward REAL DEFAULT 0,          -- 中奖金额
        profit REAL,                    -- 盈亏
        recorded_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(prediction_id) REFERENCES prediction_log(id)
    )""")

    # 资金流水表
    c.execute("""
    CREATE TABLE IF NOT EXISTS bankroll(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        issue TEXT,
        transaction_date TEXT,          -- 交易日期
        transaction_type TEXT,          -- deposit/bet/win
        amount REAL,                    -- 金额（正数为存入，负数为支出）
        balance REAL,                   -- 当前余额
        description TEXT,               -- 描述
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    )""")

    conn.commit()
    conn.close()
    print(f"[OK] 追踪数据库已初始化: {DB_FILE}")


def add_prediction(issue, nums, confidence, group_six_rate, group_three_rate,
                   bet_recommendation, bet_amount, model_version='v7'):
    """
    添加一条预测记录

    Args:
        issue: 期号
        nums: 预测数字列表，如 [5, 3, 4, 1, 6, 8]
        confidence: 置信度
        group_six_rate: 组六预估命中率
        group_three_rate: 组三预估命中率
        bet_recommendation: 投注建议字符串
        bet_amount: 建议投注金额
        model_version: 模型版本
    """
    conn = get_conn()
    c = conn.cursor()
    try:
        c.execute("""
        INSERT INTO prediction_log
            (issue, predict_date, nums, confidence, group_six_rate, group_three_rate,
             bet_recommendation, bet_amount, model_version)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            issue,
            datetime.now().strftime('%Y-%m-%d'),
            ','.join(map(str, nums)),
            confidence,
            group_six_rate,
            group_three_rate,
            bet_recommendation,
            bet_amount,
            model_version,
        ))
        conn.commit()
        pred_id = c.lastrowid
        print(f"[OK] 预测记录已保存: 期号{issue}, 数字[{','.join(map(str, nums))}], "
              f"置信度{confidence:.2f}, 建议:{bet_recommendation}")
        return pred_id
    except Exception as e:
        print(f"[WARN] 预测记录保存失败: {e}")
        return None
    finally:
        conn.close()


def add_actual(execution_id, issue, actual_bet, followed_recommendation,
               user_note='', actual_number='', hit_result='', reward=0.0):
    """
    添加一条实际执行记录

    Args:
        execution_id: 关联的预测记录ID
        issue: 期号
        actual_bet: 实际投注金额
        followed_recommendation: 是否跟随建议（0否 1是）
        user_note: 用户备注
        actual_number: 开奖号码
        hit_result: 命中结果
        reward: 中奖金额
    """
    conn = get_conn()
    c = conn.cursor()
    try:
        c.execute("""
        INSERT INTO actual_log
            (prediction_id, issue, actual_bet, followed_recommendation, user_note,
             actual_number, hit_result, reward, profit)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            execution_id,
            issue,
            actual_bet,
            followed_recommendation,
            user_note,
            actual_number,
            hit_result,
            reward,
            reward - actual_bet,
        ))
        conn.commit()
        print(f"[OK] 执行记录已保存: 期号{issue}, 实际投注{actual_bet}元, "
              f"{'跟随' if followed_recommendation else '未跟随'}建议")
        return c.lastrowid
    except Exception as e:
        print(f"[WARN] 执行记录保存失败: {e}")
        return None
    finally:
        conn.close()


def update_hit_result(execution_id, actual_number, hit_result, reward=0.0):
    """
    更新命中结果和奖金（开奖后补充）

    Args:
        execution_id: 执行记录ID
        actual_number: 开奖号码
        hit_result: 命中结果
        reward: 中奖金额
    """
    conn = get_conn()
    c = conn.cursor()
    try:
        c.execute("""
        UPDATE actual_log
        SET actual_number = ?, hit_result = ?, reward = ?, profit = reward - actual_bet
        WHERE id = ?
        """, (actual_number, hit_result, reward, execution_id))
        conn.commit()
        print(f"[OK] 命中结果已更新: 执行记录#{execution_id}")
    except Exception as e:
        print(f"[WARN] 更新命中结果失败: {e}")
    finally:
        conn.close()


def add_bankroll_transaction(issue, transaction_type, amount, description=''):
    """
    添加资金流水

    Args:
        issue: 期号
        transaction_type: deposit/bet/win
        amount: 金额（正数为存入，负数为支出）
        description: 描述
    """
    conn = get_conn()
    c = conn.cursor()
    try:
        # 获取当前余额
        c.execute("SELECT COALESCE(SUM(amount), 0) FROM bankroll")
        current_balance = c.fetchone()[0] + amount

        c.execute("""
        INSERT INTO bankroll
            (issue, transaction_date, transaction_type, amount, balance, description)
        VALUES (?, ?, ?, ?, ?, ?)
        """, (
            issue,
            datetime.now().strftime('%Y-%m-%d'),
            transaction_type,
            amount,
            amount,
            description,
        ))
        conn.commit()
        print(f"[OK] 资金流水已保存: {transaction_type} {amount}元, 余额{amount}")
    except Exception as e:
        print(f"[WARN] 资金流水保存失败: {e}")
    finally:
        conn.close()


def get_tracking_summary():
    """获取追踪统计摘要"""
    conn = get_conn()
    c = conn.cursor()

    # 总预测次数
    c.execute("SELECT COUNT(*) FROM prediction_log")
    total_predictions = c.fetchone()[0]

    # 总执行次数
    c.execute("SELECT COUNT(*) FROM actual_log")
    total_executions = c.fetchone()[0]

    # 跟随建议次数
    c.execute("SELECT COUNT(*) FROM actual_log WHERE followed_recommendation = 1")
    followed_count = c.fetchone()[0]

    # 未跟随次数
    c.execute("SELECT COUNT(*) FROM actual_log WHERE followed_recommendation = 0")
    not_followed_count = c.fetchone()[0]

    # 总投注金额
    c.execute("SELECT COALESCE(SUM(actual_bet), 0) FROM actual_log")
    total_bet = c.fetchone()[0]

    # 总中奖金额
    c.execute("SELECT COALESCE(SUM(reward), 0) FROM actual_log")
    total_reward = c.fetchone()[0]

    # 总盈亏
    c.execute("SELECT COALESCE(SUM(profit), 0) FROM actual_log")
    total_profit = c.fetchone()[0]

    # 最新记录
    c.execute("""
    SELECT p.issue, p.nums, p.confidence, p.bet_recommendation,
           a.actual_bet, a.followed_recommendation, a.actual_number, a.hit_result
    FROM prediction_log p
    LEFT JOIN actual_log a ON p.id = a.prediction_id
    ORDER BY p.issue DESC
    LIMIT 1
    """)
    latest = c.fetchone()

    summary = {
        'total_predictions': total_predictions,
        'total_executions': total_executions,
        'followed_count': followed_count,
        'not_followed_count': not_followed_count,
        'total_bet': total_bet,
        'total_reward': total_reward,
        'total_profit': total_profit,
        'latest': latest,
    }

    conn.close()
    return summary


def print_tracking_summary():
    """打印追踪统计报告"""
    summary = get_tracking_summary()

    print("\n" + "=" * 60)
    print("[TRACKING SUMMARY] 追踪统计报告")
    print("=" * 60)
    print(f"总预测次数: {summary['total_predictions']}")
    print(f"总执行次数: {summary['total_executions']}")
    print(f"跟随建议: {summary['followed_count']}次")
    print(f"未跟随建议: {summary['not_followed_count']}次")
    print(f"总投注金额: {summary['total_bet']:.0f}元")
    print(f"总中奖金额: {summary['total_reward']:.0f}元")
    print(f"总盈亏: {summary['total_profit']:.0f}元")

    if summary['latest']:
        issue, nums, conf, rec, actual_bet, followed, open_num, hit = summary['latest']
        print(f"\n最新记录:")
        print(f"  期号: {issue}")
        print(f"  预测: [{nums}]")
        print(f"  置信度: {conf:.2f}")
        print(f"  建议: {rec}")
        print(f"  实际投注: {actual_bet}元")
        print(f"  {'跟随' if followed else '未跟随'}建议")
        if open_num:
            print(f"  开奖: {open_num}, 命中: {hit}")
    print("=" * 60)


def _parse_17500_text(text):
    """解析17500 ASC 格式文本，返回 [(issue, number), ...]"""
    records = []
    for line in text.strip().split('\n'):
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        issue = parts[0]
        bai, shi, ge = parts[2], parts[3], parts[4]
        if not (bai.isdigit() and shi.isdigit() and ge.isdigit()):
            continue
        number = bai + shi + ge
        records.append((issue, number))
    return records


def _get_local_latest():
    """获取本地 txt 文件的最新期号，返回 (issue, number) 或 None"""
    if not HISTORY_TXT.exists():
        return None
    with open(HISTORY_TXT, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    for line in reversed(lines):
        parts = line.strip().split()
        if len(parts) >= 5:
            return (parts[0], parts[2] + parts[3] + parts[4])
    return None


def _get_db_latest():
    """获取数据库最新期号，返回 (issue, number) 或 None"""
    conn = sqlite3.connect(str(BASE_DIR / "config.db"))
    c = conn.cursor()
    c.execute("SELECT issue, number FROM history ORDER BY issue DESC LIMIT 1")
    row = c.fetchone()
    conn.close()
    return row


def sync_latest():
    """
    自动同步17500最新开奖到本地txt和数据库。

    返回:
        synced_count: 新同步的期数
        local_latest: 同步后的最新期号
        remote_latest: 17500最新期号
    """
    print("\n" + "=" * 60)
    print("[SYNC] 开始检查数据同步...")
    print("=" * 60)

    # 1. 从17500拉最新数据（带重试）
    r = None
    for attempt in range(3):
        try:
            r = requests.get(URL_17500, headers=HEADERS, timeout=20)
            r.encoding = "utf-8"
            if r.status_code != 200:
                print(f"[WARN] 17500请求失败: HTTP {r.status_code}, 第{attempt+1}次重试")
                continue
            remote_records = _parse_17500_text(r.text)
            break
        except Exception as e:
            print(f"[WARN] 17500请求异常: {e}, 第{attempt+1}次重试")
            import time; time.sleep(3)
            continue

    if r is None or r.status_code != 200 or not remote_records:
        print("[FAIL] 17500多次请求均失败，回退到本地txt检查")
        # 回退：仅用本地txt判断
        local_txt_latest = _get_local_latest()
        if local_txt_latest:
            return 0, local_txt_latest, local_txt_latest
        return 0, None, None

    remote_latest = remote_records[-1]  # (issue, number)
    print(f"[REMOTE] 17500最新: 期号{remote_latest[0]} ({remote_latest[1]})")

    # 2. 检查本地txt最新
    local_txt_latest = _get_local_latest()
    if local_txt_latest is None:
        print("[WARN] 本地txt文件不存在或为空，将全量同步")
        missing_records = remote_records
    elif local_txt_latest[0] == remote_latest[0]:
        print(f"[OK] 本地txt已是最新: {local_txt_latest[0]}")
        # 但仍需确保数据库也有这些数据
        local_db_latest = _get_db_latest()
        if local_db_latest and local_db_latest[0] == remote_latest[0]:
            print("[OK] 数据库已是最新")
            return 0, local_txt_latest, remote_latest
        else:
            print("[INFO] 数据库落后，开始同步数据库...")
            missing_records = remote_records
    else:
        print(f"[LOCAL] 本地txt最新: {local_txt_latest[0]}")
        missing_records = [
            rec for rec in remote_records
            if rec[0] > local_txt_latest[0]
        ]

    if not missing_records:
        print("[OK] 没有缺失数据")
        return 0, remote_latest, remote_latest

    print(f"[SYNC] 需要同步 {len(missing_records)} 期...")

    # 3. 追加到txt
    try:
        with open(HISTORY_TXT, 'a', encoding='utf-8') as f:
            for issue, number in missing_records:
                # 从17500原始文本中提取完整行（包含日期等）
                for raw_line in r.text.strip().split('\n'):
                    parts = raw_line.strip().split()
                    if len(parts) >= 5 and parts[0] == issue:
                        f.write(raw_line.strip() + '\n')
                        break
        print(f"[OK] txt已追加 {len(missing_records)} 期")
    except Exception as e:
        print(f"[FAIL] txt写入失败: {e}")
        return 0, local_txt_latest, remote_latest

    # 4. 同步到数据库
    try:
        from db import get_conn
        conn = get_conn()
        c = conn.cursor()
        inserted = 0
        for issue, number in missing_records:
            try:
                c.execute(
                    "INSERT OR IGNORE INTO history(issue, number) VALUES(?, ?)",
                    (issue, number)
                )
                if c.rowcount > 0:
                    inserted += 1
            except Exception:
                continue
        conn.commit()
        conn.close()
        print(f"[OK] 数据库已插入 {inserted} 条")
    except Exception as e:
        print(f"[FAIL] 数据库同步失败: {e}")

    new_local = _get_local_latest()
    print(f"[OK] 同步完成! 最新: {new_local[0]} ({new_local[1]})")
    print("=" * 60)
    return len(missing_records), new_local, remote_latest


def check_and_sync_before_predict():
    """
    预测前检查并同步数据。

    返回:
        (synced, local_latest, remote_latest)
        如果数据不可用则返回 (False, None, None)
    """
    synced_count, local_latest, remote_latest = sync_latest()

    if local_latest is None:
        print("[FAIL] 无法获取本地数据，请先准备历史开奖文件")
        return False, None, None

    # 检查数据是否够预测（至少需要一定数量）
    txt_exists = HISTORY_TXT.exists()
    if not txt_exists:
        print("[FAIL] 本地历史文件不存在")
        return False, None, None

    print(f"\n[READY] 数据已就绪: 最新期号{local_latest[0]} ({local_latest[1]})")
    print(f"[INFO] 下一期将是: {int(local_latest[0]) + 1}")
    return True, local_latest, remote_latest


if __name__ == "__main__":
    init_db()
    check_and_sync_before_predict()
    print_tracking_summary()
