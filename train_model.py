from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "daily_demand.csv"
MODEL_PATH = ROOT / "model.joblib"
FEATURES = ["price", "promotion", "day_of_week", "day_of_month"]


def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"]).sort_values("date")
    df["day_of_month"] = df["date"].dt.day
    return df


def main():
    df = load_data()
    split = int(len(df) * 0.8)
    train, test = df.iloc[:split], df.iloc[split:]
    model = RandomForestRegressor(n_estimators=200, random_state=42, min_samples_leaf=2)
    model.fit(train[FEATURES], train["units_sold"])
    predictions = model.predict(test[FEATURES])
    rmse = mean_squared_error(test["units_sold"], predictions) ** 0.5
    print(f"Train rows: {len(train)} | Test rows: {len(test)}")
    print(f"MAE:  {mean_absolute_error(test['units_sold'], predictions):.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²:   {r2_score(test['units_sold'], predictions):.3f}")
    joblib.dump({"model": model, "features": FEATURES}, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")
    print("Reminder: these metrics use a tiny synthetic dataset and do not show real-world performance.")


if __name__ == "__main__":
    main()
