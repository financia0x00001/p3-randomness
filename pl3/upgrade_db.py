import sqlite3
from pathlib import Path

DB_FILE = Path(__file__).parent / "config.db"

conn = sqlite3.connect(DB_FILE)
c = conn.cursor()

# 删除旧表
c.execute("DROP TABLE IF EXISTS params")

# 新参数表
c.execute("""
CREATE TABLE params(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    w50 REAL,
    w100 REAL,
    w300 REAL,
    w_trend REAL,
    w_cold REAL,
    top_k INTEGER,
    score REAL,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
)
""")

conn.commit()
conn.close()

print("[OK] params 表已升级完成")
