import requests
import time
import random
from db import get_conn

URL = "https://data.17500.cn/pl3_asc.txt"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/116.0 Safari/537.36"
}

MAX_RETRIES = 5

def fetch_latest_data():
    """
    抓取最新开奖数据
    返回一个列表，每个元素为三位数字字符串，例如 ['263', '579', ...]
    """
    retry = 0
    while retry < MAX_RETRIES:
        try:
            r = requests.get(URL, headers=HEADERS, timeout=15)
            r.encoding = "utf-8"
            if r.status_code == 429:
                wait = random.randint(5,15)
                print(f"[WARN] 429 Too Many Requests, 等待 {wait} 秒重试...")
                time.sleep(wait)
                retry += 1
                continue
            elif r.status_code != 200:
                print(f"[MISS] 网络请求失败: 状态码 {r.status_code}")
                retry += 1
                time.sleep(3)
                continue
            text = r.text.strip()
            break
        except Exception as e:
            print(f"[MISS] 网络请求异常: {e}, 重试中...")
            retry += 1
            time.sleep(3)
    else:
        print("[MISS] 重试超过最大次数，抓取失败")
        return []

    lines = text.split("\n")
    print("抓取内容前200字符:", text[:200])

    result = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            h, t, u = parts[2], parts[3], parts[4]
            if not (h.isdigit() and t.isdigit() and u.isdigit()):
                continue
            number = h + t + u
            result.append(number)
        except IndexError:
            continue

    return result

def fetch_and_save():
    """
    抓取最新开奖数据并保存到数据库
    """
    numbers = fetch_latest_data()
    if not numbers:
        print("[INFO] 没有抓取到新数据")
        return 0

    conn = get_conn()
    c = conn.cursor()
    new_count = 0

    for idx, num in enumerate(numbers):
        issue = f"auto_{idx}"  # 如果没有 issue，可以生成一个唯一值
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
    print(f"[OK] 抓取完成，新入库 {new_count} 条")
    return new_count
