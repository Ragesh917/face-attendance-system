import sqlite3
from datetime import datetime, date

DB_PATH = "data/attendance.db"

def init_db():
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS attendance(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        day TEXT,
        time TEXT,
        name TEXT,
        status TEXT
    )
    """)

    con.commit()
    con.close()


def mark_present(name):

    day = date.today().strftime("%d-%m-%Y")
    time = datetime.now().strftime("%I:%M:%S %p")

    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()

    cur.execute("SELECT * FROM attendance WHERE day=? AND name=?", (day,name))
    exists = cur.fetchone()

    if exists:
        con.close()
        return False

    cur.execute(
        "INSERT INTO attendance(day,time,name,status) VALUES (?,?,?,?)",
        (day,time,name,"Present")
    )

    con.commit()
    con.close()

    return True


def get_today():

    day = date.today().strftime("%d-%m-%Y")

    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()

    cur.execute("SELECT day,time,name,status FROM attendance WHERE day=?", (day,))
    rows = cur.fetchall()

    con.close()

    return rows