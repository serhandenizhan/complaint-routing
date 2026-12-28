"""Keep submitted complaints in a local SQLite file."""
import sqlite3
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).resolve().parents[1] / "data/complaints.db"
COLUMNS = ["created_at", "district", "neighborhood", "reporter", "text", "department", "confidence"]


class ComplaintStore:
    def __init__(self, path: Path = DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS complaints (
                created_at TEXT, district TEXT, neighborhood TEXT, reporter TEXT,
                text TEXT, department TEXT, confidence REAL)""")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def add(self, **complaint) -> None:
        # Değerler soru işaretiyle verilir, böylece metin SQL komutu gibi çalışamaz
        values = [str(complaint["created_at"])] + [complaint[c] for c in COLUMNS[1:]]
        with self._connect() as db:
            db.execute(f"INSERT INTO complaints VALUES ({','.join('?' * len(COLUMNS))})", values)

    def all(self) -> pd.DataFrame:
        with self._connect() as db:
            table = pd.read_sql_query("SELECT * FROM complaints", db)
        table["created_at"] = pd.to_datetime(table["created_at"], format="ISO8601")
        return table.sort_values("created_at", ascending=False, ignore_index=True)

    def clear(self) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM complaints")
