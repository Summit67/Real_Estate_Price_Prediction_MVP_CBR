import pickle
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import streamlit as st


# Картинка из официального сайта компании High Life
col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    st.image(
        "https://highlife.ru/upload/resize_cache/iblock/64e/950_605_1/qt2iuegm000fmvbbwo2aaty07v6kcfzp.jpg",
        width="content"
    )


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.init_db import DB_PATH, init_db

REFERENCE_DATA = PROJECT_ROOT / "data" / "Moscow_flats.csv"
TARGET_COLUMN = "price"

Labels = {
    "min_to_metro": "Минут до метро (пешком)",
    "region_of_moscow": "Округ Москвы",
    "total_area": "Общая площадь, квадратных метров",
    "living_area": "Жилая площадь, квадратных метров",
    "floor": "Этаж",
    "number_of_floors": "Этажей в доме",
    "construction_year": "Год постройки",
    "is_new": "Новостройка (0/1)",
    "is_apartments": "Апартаменты (0/1)",
    "ceiling_height": "Высота потолков, метров",
    "number_of_rooms": "Количество комнат",
}


@st.cache_data
def load_feature_meta() -> dict:
    df = pd.read_csv(REFERENCE_DATA)
    features_df = df.drop(columns=[TARGET_COLUMN])
    meta = {}
    for col in features_df.columns:
        if pd.api.types.is_numeric_dtype(features_df[col]):
            meta[col] = {
                "type": "number",
                "min": float(features_df[col].min()),
                "max": float(features_df[col].max()),
                "default": float(features_df[col].median()),
            }
        else:
            meta[col] = {
                "type": "category",
                "options": sorted(features_df[col].astype(str).unique()),
            }
    return meta


def load_models() -> pd.DataFrame:
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(
            """
            SELECT model_name, model_path, rmse, r_2
            FROM training_results
            ORDER BY id DESC
            """,
            conn,
        )


st.set_page_config("MVP сервис", layout="wide")

st.title("Прогноз стоимости жилья в Москве")
st.caption("Введите параметры квартиры, и модель оценит её стоимость.")

models_df = load_models()
if models_df.empty:
    st.warning("Сначала обучите модель на странице Train.")
    st.stop()

model_names = models_df["model_name"].tolist()
selected_name = st.selectbox("Выберите модель, которую вы хотите использовать для прогнозирования", model_names)
model_row = models_df.loc[models_df["model_name"] == selected_name].iloc[0]

model_path = PROJECT_ROOT / model_row["model_path"]
if not model_path.is_file():
    st.error(f"Файл модели не найден: {model_path}")
    st.stop()

with open(model_path, "rb") as f:
    model = pickle.load(f)

feature_meta = load_feature_meta()
feature_names = list(model.feature_names_)

with st.form("predict_form"):
    st.subheader("Параметры квартиры")
    values = {}
    for col in feature_names:
        label = Labels.get(col, col)
        meta = feature_meta.get(col)
        if meta and meta["type"] == "category":
            values[col] = st.selectbox(label, meta["options"])
        elif meta:
            values[col] = st.number_input(
                label,
                min_value=meta["min"],
                max_value=meta["max"],
                value=meta["default"],
            )
        else:
            values[col] = st.number_input(label, value=0.0)

    submit = st.form_submit_button("Рассчитать стоимость")

if submit:
    X = pd.DataFrame([values])[feature_names]
    predicted_price = float(model.predict(X)[0])
    st.success(f"Прогнозируемая стоимость вашей квартиры: **{round(predicted_price, 2)} рублей**")
    st.caption(
        f"Используемая модель: {selected_name}, RMSE: {round(model_row['rmse'], 2)}, R_2: {round(model_row['r_2'], 3)}"
    )
