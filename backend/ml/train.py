from pathlib import Path
import pickle
import sqlite3

from utils.init_db import DB_PATH, init_db

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from catboost import CatBoostRegressor

from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

def train_model(
    filename: str,
    target_column: str,
    model_name: str,
    train_size: float,
    cat_features: list[str] | None = None,
):
    init_db()
    path = Path("data") / filename
    df = pd.read_csv(path)

    X = df.drop(columns=[target_column])
    y = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=train_size, random_state=42
    )

    model = CatBoostRegressor(iterations=500, depth=6, learning_rate=0.1, loss_function="RMSE", verbose=100)
    model.fit(
        X_train,
        y_train,
        cat_features=cat_features or [],
        early_stopping_rounds=50,
    )

    y_pred = model.predict(X_test)

    rmse = root_mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r_2 = r2_score(y_test, y_pred)

    Path("models").mkdir(exist_ok=True)
    model_path = Path("models") / f"{model_name}.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO training_results (model_name, rmse, mae, r_2, model_path) VALUES (?, ?, ?, ?, ?)",
            (model_name, rmse, mae, r_2, str(model_path)),
        )
        conn.commit()

    return {"RMSE": rmse, "MAE": mae, "R_2": r_2, "model_path": str(model_path)}