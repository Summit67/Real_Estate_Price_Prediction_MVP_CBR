import os

import pandas as pd
import requests
import streamlit as st


st.title("Train CatBoostRegressor")

os.makedirs("data", exist_ok=True)
files = os.listdir("data")
filename = st.selectbox("Файл данных в data/", files) if files else None

column_options = []
if filename:
    df = pd.read_csv(os.path.join("data", filename))
    column_options = df.columns.tolist()

with st.form("train_form"):
    cat_features = st.multiselect("Категориальные признаки", options=column_options)
    target_column = st.selectbox("Целевая переменная", options=column_options)
    model_name = st.text_input("Название модели")
    train_size = st.number_input("Размер обучающей выборки", 0.1, 0.9, 0.8, 0.1)
    submit = st.form_submit_button("Обучить модель")

if submit:
    if not filename:
        st.error("Выберите файл данных")
    else:
        r = requests.post(
            "http://localhost:8000/train",
            json={
                "filename": filename,
                "model_name": model_name,
                "train_size": train_size,
                "target_column": target_column,
                "cat_features": cat_features,
            },
        )
        st.write(r.json())