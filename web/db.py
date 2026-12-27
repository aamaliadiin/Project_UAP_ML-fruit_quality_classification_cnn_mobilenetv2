"""Riwayat pengecekan disimpan di SQLite (web/instance/riwayat.db)."""
import shutil
import sqlite3
from pathlib import Path

INSTANCE = Path(__file__).resolve().parent / "instance"
IMG_DIR = INSTANCE / "images"
DB_PATH = INSTANCE / "riwayat.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS cek (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    waktu TEXT NOT NULL,
    nama_file TEXT,
    sumber TEXT NOT NULL,        -- upload / contoh
    label_asli TEXT,             -- hanya untuk foto contoh dari data/demo
    model TEXT NOT NULL,
    pred_label TEXT NOT NULL,    -- mis. apple_bad
    keyakinan REAL NOT NULL,
    top3 TEXT
);
CREATE TABLE IF NOT EXISTS pengaturan (
    kunci TEXT PRIMARY KEY,
    nilai TEXT
);
"""


def connect():
    INSTANCE.mkdir(exist_ok=True)
    IMG_DIR.mkdir(exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init():
    with connect() as con:
        con.executescript(SCHEMA)


def clear():
    with connect() as con:
        con.execute("DELETE FROM cek")
    shutil.rmtree(IMG_DIR, ignore_errors=True)
    IMG_DIR.mkdir(exist_ok=True)


def get_setting(key, default=None):
    with connect() as con:
        row = con.execute("SELECT nilai FROM pengaturan WHERE kunci=?", (key,)).fetchone()
    return row["nilai"] if row else default


def set_setting(key, value):
    with connect() as con:
        con.execute(
            "INSERT INTO pengaturan(kunci, nilai) VALUES(?, ?) "
            "ON CONFLICT(kunci) DO UPDATE SET nilai=excluded.nilai",
            (key, str(value)),
        )
