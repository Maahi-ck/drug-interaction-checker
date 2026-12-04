"""SQLite persistence for patients' prescription checks (audit history)."""
import json
import os
import sqlite3
from datetime import datetime, timezone

DB_PATH = os.environ.get("DDI_DB", os.path.join(os.path.dirname(__file__), "..", "ddi.db"))


def _conn():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def init_db():
    with _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS checks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name TEXT, created_at TEXT, drugs TEXT, patient TEXT, risk_level TEXT, result TEXT)""")


def save_check(patient_name, drugs, patient, result):
    with _conn() as c:
        cur = c.execute(
            "INSERT INTO checks (patient_name, created_at, drugs, patient, risk_level, result) VALUES (?,?,?,?,?,?)",
            (patient_name, datetime.now(timezone.utc).isoformat(), json.dumps(drugs),
             json.dumps(patient), result["risk_level"], json.dumps(result)))
        return cur.lastrowid


def list_checks(limit=50):
    with _conn() as c:
        rows = c.execute("SELECT id, patient_name, created_at, drugs, risk_level FROM checks ORDER BY id DESC LIMIT ?",
                         (limit,)).fetchall()
    return [dict(r, drugs=json.loads(r["drugs"])) for r in rows]
