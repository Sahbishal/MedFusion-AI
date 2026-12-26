import os, sqlite3
from pathlib import Path
from contextlib import contextmanager
ROOT=Path(__file__).resolve().parents[1]
STATE=Path(os.environ.get("MEDFUSION_STATE",ROOT/".state"))
STATE.mkdir(parents=True,exist_ok=True)
DATABASE_URL=os.environ.get("DATABASE_URL","")
@contextmanager
def connect():
    if DATABASE_URL.startswith(("postgresql://","postgres://")):
        import psycopg
        from psycopg.rows import dict_row
        db=psycopg.connect(DATABASE_URL,row_factory=dict_row)
    else:
        db=sqlite3.connect(STATE/"medfusion.sqlite3");db.row_factory=sqlite3.Row;db.execute("PRAGMA foreign_keys=ON")
    try: yield db;db.commit()
    except Exception:db.rollback();raise
    finally:db.close()
def execute(db,sql,params=()):
    if DATABASE_URL.startswith(("postgresql://","postgres://")):sql=sql.replace("?","%s")
    return db.execute(sql,params)
def init():
    with connect() as db:
        execute(db,"CREATE TABLE IF NOT EXISTS users (id TEXT PRIMARY KEY, email TEXT UNIQUE NOT NULL, name TEXT NOT NULL, password TEXT NOT NULL, role TEXT NOT NULL)")
        execute(db,"CREATE TABLE IF NOT EXISTS analyses (id TEXT PRIMARY KEY, owner TEXT NOT NULL REFERENCES users(id), modality TEXT NOT NULL, created TEXT NOT NULL, status TEXT NOT NULL, result TEXT NOT NULL, review TEXT)")
        execute(db,"CREATE INDEX IF NOT EXISTS analyses_owner ON analyses(owner, created)")
        execute(db,"CREATE TABLE IF NOT EXISTS audit (id TEXT PRIMARY KEY, actor TEXT NOT NULL, action TEXT NOT NULL, target TEXT NOT NULL, created TEXT NOT NULL)")
