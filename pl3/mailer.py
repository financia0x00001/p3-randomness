import os
import smtplib
from email.mime.text import MIMEText
from email.header import Header
import db

MAIL_HOST = os.getenv('MAIL_HOST')
MAIL_PORT = int(os.getenv('MAIL_PORT', '465'))
MAIL_USER = os.getenv('MAIL_USER')
MAIL_PASS = os.getenv('MAIL_PASS')
MAIL_TO   = os.getenv('MAIL_TO')

def send_mail(subject, content):
    if not all([MAIL_HOST, MAIL_USER, MAIL_PASS, MAIL_TO]):
        print('[WARN] 邮件配置不完整，跳过发送')
        return

    msg = MIMEText(content, 'plain', 'utf-8')
    msg['From'] = MAIL_USER
    msg['To'] = MAIL_TO
    msg['Subject'] = Header(subject, 'utf-8')

    try:
        server = smtplib.SMTP_SSL(MAIL_HOST, MAIL_PORT, timeout=10)
        server.login(MAIL_USER, MAIL_PASS)
        server.sendmail(MAIL_USER, [MAIL_TO], msg.as_string())
        server.quit()
        print('📧 邮件发送成功')
    except Exception as e:
        print('[MISS] 邮件发送失败:', e)

def get_profit_summary():
    conn = db.get_conn()
    c = conn.cursor()
    row = c.execute('''
        SELECT 
            COUNT(*),
            COALESCE(SUM(bet),0),
            COALESCE(SUM(reward),0),
            COALESCE(SUM(profit),0),
            COALESCE(SUM(CASE WHEN profit > 0 THEN 1 ELSE 0 END),0)
        FROM stats
    ''').fetchone()
    conn.close()
    total_cnt, total_bet, total_reward, total_profit, win_cnt = row
    win_rate = (win_cnt / total_cnt * 100) if total_cnt else 0
    return {
        'total_cnt': total_cnt,
        'total_bet': total_bet,
        'total_reward': total_reward,
        'total_profit': total_profit,
        'win_rate': round(win_rate,2)
    }
