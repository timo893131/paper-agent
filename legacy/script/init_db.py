# script/init_db.py
# Creates the database named by DB_NAME (if missing) and the papers table.
# Optional: the app also creates the table on startup (src/database.py).

import os
import psycopg2
from psycopg2 import sql
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT
from dotenv import load_dotenv

load_dotenv()

db_name = os.getenv("DB_NAME", "llm_papers")
db_params = {
    "host": os.getenv("DB_HOST"),
    "port": os.getenv("DB_PORT"),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD"),
}

# 1️⃣ 建立資料庫（連線到預設 postgres）
conn = psycopg2.connect(dbname="postgres", **db_params)
conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
cur = conn.cursor()

cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (db_name,))
if not cur.fetchone():
    cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(db_name)))
    print(f"✅ 資料庫 {db_name} 已建立")
else:
    print(f"⚠️ 資料庫 {db_name} 已存在")

cur.close()
conn.close()

# 2️⃣ 建立資料表（schema 與 src/database.py 一致）
conn2 = psycopg2.connect(dbname=db_name, **db_params)
cur2 = conn2.cursor()

cur2.execute("""
    CREATE TABLE IF NOT EXISTS papers (
        id SERIAL PRIMARY KEY,
        title TEXT NOT NULL,
        abstract TEXT,
        source TEXT,
        file_hash TEXT UNIQUE,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
""")
conn2.commit()

print("✅ 資料表 papers 已建立")

cur2.close()
conn2.close()
