import sqlite3
from pathlib import Path

# Windows 路径
BASE_DIR = Path(__file__).parent
DB_FILE = BASE_DIR / "config.db"


def get_conn():
    return sqlite3.connect(DB_FILE)


def init_db():
    conn = get_conn()
    c = conn.cursor()

    # 历史开奖
    c.execute("""
    CREATE TABLE IF NOT EXISTS history(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        issue TEXT UNIQUE,
        number TEXT,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    )""")

    # 参数表（兼容新旧模型）
    c.execute("""
    CREATE TABLE IF NOT EXISTS params(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        top_k INTEGER,
        recent_n INTEGER,
        w_hot REAL,
        w_trend REAL,
        w_cold REAL,
        markov_weight REAL DEFAULT 0.3,
        decay_base REAL DEFAULT 0.95,
        sum_weight REAL DEFAULT 0.15,
        score REAL,
        updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
    )""")

    # 统计表
    c.execute("""
    CREATE TABLE IF NOT EXISTS stats(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        issue TEXT,
        predict_h TEXT,
        predict_t TEXT,
        predict_u TEXT,
        open_number TEXT,
        hit_h INTEGER,
        hit_t INTEGER,
        hit_u INTEGER,
        bet INTEGER,
        reward INTEGER,
        profit INTEGER,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    )""")

    conn.commit()
    conn.close()


# ----------------------------
# 新增函数，兼容 app.py
# ----------------------------

def save_new_data(numbers, issues=None):
    """
    保存最新抓取的号码到数据库
    numbers: ['263','579',...]
    issues: 对应的期号列表，如果没有则自动生成
    返回新入库条数
    """
    conn = get_conn()
    c = conn.cursor()
    new_count = 0

    if issues is None:
        issues = [f"auto_{i}" for i in range(len(numbers))]

    for issue, num in zip(issues, numbers):
        try:
            c.execute(
                "INSERT OR IGNORE INTO history(issue, number) VALUES(?, ?)",
                (issue, num)
            )
            if c.rowcount > 0:
                new_count += 1
        except Exception as e:
            print(f"[WARN] 数据库插入失败: {e}")
            continue

    conn.commit()
    conn.close()
    return new_count


def get_history_nums(pos='百位'):
    """
    获取历史某个位的数字列表
    pos: '百位','十位','个位'
    返回 ['2','5','3',...]
    """
    idx_map = {'百位': 0, '十位': 1, '个位': 2}
    idx = idx_map.get(pos, 0)

    conn = get_conn()
    c = conn.cursor()
    c.execute("SELECT number FROM history ORDER BY issue ASC")
    rows = c.fetchall()
    conn.close()

    result = []
    for r in rows:
        num = r[0]
        if len(num) == 3:
            result.append(num[idx])
    return result


def get_history_all():
    """
    获取全部历史数字列表 ['263','579',...]
    """
    conn = get_conn()
    c = conn.cursor()
    c.execute("SELECT number FROM history ORDER BY issue ASC")
    rows = c.fetchall()
    conn.close()
    return [r[0] for r in rows]


def load_history_from_file(file_path):
    """
    从 pl3开奖历史.txt 文件加载完整历史数据到 SQLite
    用于初始化/同步数据库
    返回入库条数
    """
    conn = get_conn()
    c = conn.cursor()
    inserted = 0
    skipped = 0

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue

            issue = parts[0]     # 期号
            date = parts[1]      # 日期
            bai = parts[2]       # 百位
            shi = parts[3]       # 十位
            ge = parts[4]        # 个位

            number = bai + shi + ge

            try:
                c.execute(
                    "INSERT OR IGNORE INTO history(issue, number) VALUES(?, ?)",
                    (issue, number)
                )
                if c.rowcount > 0:
                    inserted += 1
                else:
                    skipped += 1
            except Exception as e:
                print(f"[WARN] 插入失败: {issue}, {e}")
                continue

    conn.commit()
    conn.close()
    print(f"[OK] 从文件加载完成: 新插入 {inserted} 条, 跳过 {skipped} 条（已存在）")
    return inserted


if __name__ == "__main__":
    # 测试：从文件加载数据
    data_file = Path(__file__).parent.parent / "pl3开奖历史.txt"
    if data_file.exists():
        print(f"[LOAD] 正在从 {data_file} 加载数据...")
        load_history_from_file(str(data_file))
        total = len(get_history_all())
        print(f"\n[OK] 数据库中现有 {total} 条记录")
    else:
        print(f"[WARN] 数据文件不存在: {data_file}")
