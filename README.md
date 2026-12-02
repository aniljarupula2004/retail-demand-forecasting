# Retail Demand Forecasting

A learning project that trains a Random Forest regression model to estimate daily retail units sold and provides a small Streamlit interface.

## Features
- Uses price, promotion status, weekday, and day of month as input features.
- Preserves date order when splitting train and test data.
- Reports MAE, RMSE, and R² on the held-out portion.
- Includes a simple interactive Streamlit app.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/train_model.py
streamlit run app.py
```

Train the model before launching the app; the generated `model.joblib` is intentionally excluded from Git.

## Dataset and limitations
The included daily demand dataset is synthetic and intentionally small. Metrics are illustrative only, and this model is not suitable for operational forecasting without real data, feature engineering, validation, and monitoring.

## Possible improvements
- Add lag/rolling demand features and a stronger time-series baseline.
- Compare against a naive forecast.
- Validate on multiple time windows and document limitations.
