import sys
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.init_db import DB_PATH, init_db


init_db()

st.caption(f"База данных: {DB_PATH}")

with sqlite3.connect(DB_PATH) as conn:
    df = pd.read_sql_query(
        "SELECT * FROM training_results ORDER BY id DESC",
        conn,
    )

st.dataframe(df, use_container_width=True)