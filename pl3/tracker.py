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
import re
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
    profit 在 Python 中预先计算，避免 SQLite SET 子句使用旧值的问题。
    """
    conn = get_conn()
    c = conn.cursor()
    try:
        c.execute("SELECT actual_bet FROM actual_log WHERE id = ?", (execution_id,))
        row = c.fetchone()
        if row is None:
            print(f"[WARN] 执行记录#{execution_id} 不存在")
            return
        actual_bet = row[0]
        profit = reward - actual_bet
        c.execute("""
        UPDATE actual_log
        SET actual_number = ?, hit_result = ?, reward = ?, profit = ?
        WHERE id = ?
        """, (actual_number, hit_result, reward, profit, execution_id))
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
        amount: 金额（正数为存入/中奖，负数为支出）
        description: 描述
    """
    conn = get_conn()
    c = conn.cursor()
    try:
        # 计算本笔交易后的累计余额
        c.execute("SELECT COALESCE(SUM(amount), 0) FROM bankroll")
        balance_after = c.fetchone()[0] + amount

        c.execute("""
        INSERT INTO bankroll
            (issue, transaction_date, transaction_type, amount, balance, description)
        VALUES (?, ?, ?, ?, ?, ?)
        """, (
            issue,
            datetime.now().strftime('%Y-%m-%d'),
            transaction_type,
            amount,
            balance_after,
            description,
        ))
        conn.commit()
        print(f"[OK] 资金流水已保存: {transaction_type} {amount:+.0f}元, 余额{balance_after:.0f}元")
    except Exception as e:
        print(f"[WARN] 资金流水保存失败: {e}")
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 开奖形态识别 & 命中判定（组六/组三/直选/豹子）
# ---------------------------------------------------------------------------

REWARD_MAP = {
    'zu6': 173,
    'zu3': 346,
    'direct': 1040,
}


def normalize_digits(value):
    """
    将任意输入标准化为长度为 3 的数字串，便于后续判定。

    >>> normalize_digits('305')          -> '305'
    >>> normalize_digits('3,0,5')        -> '305'
    >>> normalize_digits([3, 0, 5])      -> '305'
    """
    if isinstance(value, (list, tuple, set)):
        raw = ''.join(str(int(x)) for x in value)
    elif value is None:
        raw = ''
    else:
        raw = str(value)

    # 允许 "3-0-5"、"3,0,5"、"3 0 5" 这类写法
    cleaned = re.sub(r'\D', '', raw)

    if len(cleaned) < 3:
        raise ValueError(f"无法从 {value!r} 中解析出3位开奖号码")
    if len(cleaned) > 3:
        cleaned = cleaned[-3:]
    return cleaned


def classify_open_form(number):
    """
    判断排列三开奖形态：组六 / 组三 / 豹子。

    规则：
    - 3个互不相同的数字 → 组六
    - 有且仅有2种数字（含一对） → 组三
    - 3个数字全部相同 → 豹子
    """
    num = normalize_digits(number)
    uniq = len(set(num))
    if uniq == 1:
        return '豹子'
    if uniq == 2:
        return '组三'
    return '组六'


def _detect_bet_type(text=''):
    """
    尝试从 user_note / bet_recommendation 推断投注形态。

    返回:
        'zu6'  /  'zu3'  /  'direct'  /  None
    """
    s = text or ''
    lower = s.lower()

    if '直选' in lower or 'zx' in lower:
        return 'direct'
    if '组三' in lower or '组选3' in lower or 'zu3' in lower:
        return 'zu3'
    if '组六' in lower or '组选6' in lower or 'zu6' in lower:
        return 'zu6'

    return None


def parse_predict_nums(value):
    """
    解析预测6码（兼容数据库存法 "5,0,8,3,4,1" 与列表/元组）。
    """
    if value is None:
        return set()
    if isinstance(value, (list, tuple, set)):
        nums = {int(x) % 10 for x in value if str(x).strip().isdigit()}
        return nums

    s = str(value)
    parts = re.split(r'[,，\s]+', s.strip())
    nums = set()
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if p.isdigit():
            nums.add(int(p) % 10)
        else:
            # 兼容 "[5, 0, 8]" 格式
            sub = re.findall(r'\d+', p)
            for d in sub:
                nums.add(int(d) % 10)
    return nums


def _hit_direct(number, predicted_nums):
    """
    判定直选命中。

    支持两种约定：
      - predicted_nums = "3,0,5" / [3, 0, 5] 恰好 3 位时，当作直选单式，逐位比对；
      - 其他格式（如 6 码列表/字符串）当作全位共享的直选复式，要求每位数字都在候选集中。
    """
    if predicted_nums is None:
        raise ValueError("直选判定需要传入 predicted_nums")

    if isinstance(predicted_nums, (list, tuple, set)):
        digits = ''.join(str(int(x)) for x in predicted_nums)
    else:
        digits = ''.join(re.findall(r'\d+', str(predicted_nums)))

    pred_set = {int(ch) for ch in digits}

    if len(digits) == 3:
        return digits == number

    return all(int(ch) in pred_set for ch in number)


def judge_bet_hit(actual_number, predicted_nums=None,
                  bet_type=None,
                  user_note='', bet_recommendation=''):
    """
    判定一次投注是否命中。

    参数:
        actual_number:    开奖号码，如 '305'
        predicted_nums:   投注号码集合，如 '5,0,8,3,4,1' 或 [5,0,8,3,4,1]
        bet_type:         投注形态，'zu6' / 'zu3' / 'direct' / None(自动推断)
        user_note:        actual_log.user_note，辅助自动推断
        bet_recommendation:prediction_log.bet_recommendation，辅助自动推断

    返回:
        dict:
        {
            'form':           '组六' / '组三' / '豹子',
            'bet_type':       'zu6' / 'zu3' / 'direct',
            'hit':            bool,
            'hit_result':     str,
            'reward':         float,
            'matched_digits': list[int],
            'missed_digits':  list[int],
        }
    """
    number = normalize_digits(actual_number)
    form = classify_open_form(number)

    # 若调用方没显式传 bet_type，则从备注推断；仍无法推断则按 CLAUDE.md 默认策略为组六复式
    bt = bet_type
    if not bt or bt in ('auto', '自动'):
        bt = (
            _detect_bet_type(user_note)
            or _detect_bet_type(bet_recommendation)
            or 'zu6'
        )

    # 提取开奖号码中参与判定的“目标数字”
    if bt == 'direct':
        hit = _hit_direct(number, predicted_nums)
        label = '直选中' if hit else f'直选未中(开奖{form})'
        matched = [int(ch) for ch in number] if hit else []
        missed = [] if hit else [int(ch) for ch in number]

    elif bt == 'zu3':
        # 组三复式：开奖必须为组三，且组三中出现的两种数字均在预测集内
        pred_set = parse_predict_nums(predicted_nums) if predicted_nums is not None else set()
        unique_in_open = sorted(set(number))
        matched = [int(d) for d in unique_in_open if int(d) in pred_set]
        missed = [int(d) for d in unique_in_open if int(d) not in pred_set]

        if form == '组三' and not missed:
            label = '组三命中'
            hit = True
        elif form == '组三':
            label = '组三未中'
            hit = False
        elif form == '豹子':
            label = '组三未中(开奖豹子)'
            hit = False
        else:
            label = '组三未中(开奖组六)'
            hit = False

    else:
        # 组六复式（默认）
        pred_set = parse_predict_nums(predicted_nums) if predicted_nums is not None else set()
        if not pred_set:
            # 无可参考号码，退回逐位统计
            label = f'无法判定({form})'
            hit = False
            return {
                'form': form,
                'bet_type': bt,
                'hit': hit,
                'hit_result': label,
                'reward': 0.0,
                'matched_digits': [],
                'missed_digits': [],
            }

        if form != '组六':
            # 组六复式只覆盖组六形态开奖；组三/豹子均不中奖
            label = f'组六未中(开奖{form})'
            hit = False
            reward = 0.0
            return {
                'form': form,
                'bet_type': bt,
                'hit': hit,
                'hit_result': label,
                'reward': reward,
                'matched_digits': [],
                'missed_digits': [],
            }

        unique_in_open = sorted(set(number))
        matched = [int(d) for d in unique_in_open if int(d) in pred_set]
        missed = [int(d) for d in unique_in_open if int(d) not in pred_set]

        if not missed:
            label = '组六命中'
            hit = True
        else:
            label = '组六未中'
            hit = False

    reward = REWARD_MAP[bt] if hit else 0.0

    return {
        'form': form,
        'bet_type': bt,
        'hit': hit,
        'hit_result': label,
        'reward': reward,
        'matched_digits': matched,
        'missed_digits': missed,
    }


def auto_update_hit_result(execution_id, actual_number, bet_type='auto'):
    """
    自动关联 prediction_log，推断投注形态并更新开奖/命中/奖金/盈亏。

    比手动 update_hit_result 更省心：只需要传入 execution_id 和 actual_number。
    """
    conn = get_conn()
    c = conn.cursor()
    try:
        c.execute("""
            SELECT al.id, al.issue, al.actual_bet, al.user_note,
                   pl.nums, pl.bet_recommendation
            FROM actual_log al
            JOIN prediction_log pl ON pl.id = al.prediction_id
            WHERE al.id = ?
        """, (execution_id,))
        row = c.fetchone()
        if not row:
            print(f"[WARN] 执行记录#{execution_id} 不存在")
            return None

        _rid, _issue, actual_bet, user_note, pred_nums_raw, pred_rec = row
        inferred_type = (
            bet_type if bet_type not in ('auto', '自动')
            else (_detect_bet_type(user_note) or _detect_bet_type(pred_rec) or 'zu6')
        )

        judged = judge_bet_hit(
            actual_number=actual_number,
            predicted_nums=pred_nums_raw,
            bet_type=inferred_type,
            user_note=user_note,
            bet_recommendation=pred_rec,
        )

        reward = judged['reward']
        profit = reward - (actual_bet or 0)

        c.execute("""
            UPDATE actual_log
               SET actual_number = ?,
                   hit_result = ?,
                   reward = ?,
                   profit = ?
             WHERE id = ?
        """, (actual_number, judged['hit_result'], reward, profit, execution_id))

        conn.commit()

        print(
            f"[OK] 自动判定完成: 执行记录#{execution_id} "
            f"-> {judged['hit_result']} | 盈亏{profit:+.0f}元"
        )
        return judged

    except Exception as e:
        print(f"[FAIL] 自动判定执行记录#{execution_id} 失败: {e}")
        return None
    finally:
        conn.close()


def _run_tests():
    """内建轻量级回归测试"""

    # ---- classify_open_form ----
    assert classify_open_form('305') == '组六'
    assert classify_open_form('719') == '组六'
    assert classify_open_form('595') == '组三'
    assert classify_open_form('888') == '豹子'
    assert classify_open_form('12,3,4') == '组六'
    assert classify_open_form([7, 0, 1]) == '组六'

    # ---- 默认按组六复式判定（CLAUDE.md 中的推荐策略） ----

    # 2026199 开奖 305, 预测 [5,0,8,3,4,1] → 3/0/5 全在 → 命中组六
    r = judge_bet_hit('305', '5,0,8,3,4,1')
    assert r['form'] == '组六', r
    assert r['bet_type'] == 'zu6', r
    assert r['hit'] is True, r
    assert r['hit_result'] == '组六命中', r
    assert r['reward'] == 173, r
    assert sorted(r['matched_digits']) == [0, 3, 5], r
    assert r['missed_digits'] == [], r

    # 2026195 开奖 595, 预测 [3,8,7,1,0,4] → 不含5/9 → 未中，且开奖为组三
    r = judge_bet_hit('595', '3,8,7,1,0,4')
    assert r['form'] == '组三', r
    assert r['bet_type'] == 'zu6', r
    assert r['hit'] is False, r
    assert r['hit_result'] == '组六未中(开奖组三)', r
    assert r['reward'] == 0, r
    assert r['missed_digits'] == [], r

    # 用户从 note 里标注了“组三”或 “zu3”，应自动使用组三规则
    r = judge_bet_hit('595', '5,9,0,3,2,1', user_note='投注组三复式 59')
    assert r['bet_type'] == 'zu3', r
    assert r['hit'] is True, r
    assert r['hit_result'] == '组三命中', r
    assert r['reward'] == 346, r

    # 直选标记：用户备注含“直选”
    r = judge_bet_hit('305', '3,0,5', bet_type='direct')
    assert r['bet_type'] == 'direct', r
    assert r['hit'] is True, r
    assert r['reward'] == 1040, r

    r = judge_bet_hit('305', '3,1,5', bet_type='direct')
    assert r['bet_type'] == 'direct', r
    assert r['hit'] is False, r
    assert r['reward'] == 0, r

    # 格式兼容性
    r = judge_bet_hit('305', '[5, 0, 8, 3, 4, 1]')
    assert r['hit'] is True, r

    r = judge_bet_hit('305', [5, 0, 8, 3, 4, 1])
    assert r['hit'] is True, r

    # ---- 边界/异常 ----
    try:
        normalize_digits('30')
        raise AssertionError("normalize_digits 应该对长度不足3报错")
    except ValueError:
        pass

    print("[OK] 命中判定逻辑自测通过")


if __name__ == '__main__':
    _run_tests()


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
    print(f"总盈亏: {summary['total_profit']:.2f}元")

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
    """解析17500 ASC格式文本，返回 [(issue, number), ...]"""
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


def _load_local_issues_set():
    """返回本地txt中已有的期号集合，用于去重判断"""
    if not HISTORY_TXT.exists():
        return set()
    seen = set()
    try:
        with open(HISTORY_TXT, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    seen.add(parts[0])
    except Exception:
        return set()
    return seen


def _append_missing_to_txt(missing_records, raw_text):
    """幂等追加：只写入本地txt中缺失的期号，避免重复"""
    seen = _load_local_issues_set()
    lines_by_issue = {}
    for line in raw_text.strip().split('\n'):
        parts = line.strip().split()
        if len(parts) >= 5:
            lines_by_issue[parts[0]] = line.strip()

    to_write = []
    for issue, _number in missing_records:
        if issue not in seen and issue in lines_by_issue:
            to_write.append(lines_by_issue[issue])

    if not to_write:
        print("[OK] 本地txt已是最新，无需追加")
        return 0

    try:
        with open(HISTORY_TXT, 'a', encoding='utf-8') as f:
            for line in to_write:
                f.write(line + '\n')
        return len(to_write)
    except Exception as e:
        print(f"[FAIL] txt写入失败: {e}")
        return 0


def _get_db_latest():
    """获取config.db中的最新期号，用于辅助判断"""
    db_path = BASE_DIR / "config.db"
    if not db_path.exists():
        return None
    try:
        conn = sqlite3.connect(str(db_path))
        c = conn.cursor()
        tables = [row[0] for row in c.execute(
            "SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        if "history" not in tables:
            conn.close()
            return None
        cols = [row[1] for row in c.execute("PRAGMA table_info(history)").fetchall()]
        col_names = [c_name for c_name, *_ in cols]
        if "issue" not in col_names or "number" not in col_names:
            conn.close()
            return None
        c.execute("SELECT issue, number FROM history ORDER BY issue DESC LIMIT 1")
        row = c.fetchone()
        conn.close()
        return row
    except Exception as e:
        print(f"[WARN] 读取config.db失败: {e}")
        return None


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
        # 检查数据库是否有这些数据
        local_db_latest = _get_db_latest()
        if local_db_latest and local_db_latest[0] == remote_latest[0]:
            print("[OK] 数据库已是最新")
            return 0, local_txt_latest, remote_latest
        else:
            print("[INFO] 数据库落后，但txt已是最新")
            return 0, local_txt_latest, remote_latest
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

    # 3. 幂等追加到txt
    inserted_txt = _append_missing_to_txt(missing_records, r.text)
    print(f"[OK] txt已追加 {inserted_txt} 期")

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
    return inserted_txt, new_local, remote_latest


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

    # 检查数据是否够预测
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
