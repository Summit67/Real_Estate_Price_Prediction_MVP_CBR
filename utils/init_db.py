import sqlite3
from pathlib import Path


DB_PATH = Path(__file__).resolve().parent.parent / "models.db"


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS training_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL,
                rmse REAL,
                mae REAL,
                r_2 REAL,
                model_path TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()


if __name__ == "__main__":
    init_db()
    print(f"База инициализирована: {DB_PATH}")