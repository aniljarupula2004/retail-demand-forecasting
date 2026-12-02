from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.joblib"

st.set_page_config(page_title="Retail Demand Forecast", page_icon="📈")
st.title("Retail Demand Forecasting")
st.write("Estimate daily unit demand using a demonstration machine-learning model.")
st.caption("Educational demo only: trained on a small synthetic dataset, not real business data.")

if not MODEL_PATH.exists():
    st.warning("Model file not found. Run `python src/train_model.py` first.")
    st.stop()

bundle = joblib.load(MODEL_PATH)
model, features = bundle["model"], bundle["features"]
price = st.number_input("Price", min_value=0.1, value=20.0, step=1.0)
promotion = st.selectbox("Promotion active?", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
day_of_week = st.selectbox("Day of week", list(range(7)), format_func=lambda x: ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][x])
day_of_month = st.slider("Day of month", 1, 31, 15)

if st.button("Estimate demand"):
    row = pd.DataFrame([[price, promotion, day_of_week, day_of_month]], columns=features)
    estimate = max(0, float(model.predict(row)[0]))
    st.metric("Estimated units sold", f"{estimate:.1f}")
