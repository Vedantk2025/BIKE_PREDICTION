from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "SeoulBikeData.csv"
MODEL_PATH = BASE_DIR / "models" / "bike_model.joblib"
REPORT_PATH = BASE_DIR / "reports" / "model_metrics.json"

TARGET = "Rented Bike Count"
NUMERIC = [
    "Year", "Month", "DayOfWeek", "Hour",
    "Temperature(°C)", "Humidity(%)", "Wind speed (m/s)",
    "Visibility (10m)", "Dew point temperature(°C)",
    "Solar Radiation (MJ/m2)", "Rainfall(mm)", "Snowfall (cm)"
]
CATEGORICAL = ["Seasons", "Holiday", "Functioning Day"]
FEATURES = NUMERIC + CATEGORICAL
SOURCE_COLUMNS = [
    "Date", TARGET, "Hour", "Temperature(°C)", "Humidity(%)",
    "Wind speed (m/s)", "Visibility (10m)", "Dew point temperature(°C)",
    "Solar Radiation (MJ/m2)", "Rainfall(mm)", "Snowfall (cm)",
    "Seasons", "Holiday", "Functioning Day"
]

def prepare_data(df):
    missing = sorted(set(SOURCE_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    df = df[SOURCE_COLUMNS].copy()
    if df.isna().any().any():
        nulls = df.isna().sum()
        raise ValueError(f"Dataset contains null values: {nulls[nulls > 0].to_dict()}")
    df = df.drop_duplicates().copy()
    df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y", errors="raise")
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["DayOfWeek"] = df["Date"].dt.dayofweek
    df = df.sort_values(["Date", "Hour"]).reset_index(drop=True)
    df[TARGET] = pd.to_numeric(df[TARGET], errors="raise")
    if (df[TARGET] < 0).any():
        raise ValueError("Target contains negative rental counts.")
    return df

def main():
    df = prepare_data(pd.read_csv(DATA_PATH, encoding="unicode_escape"))
    X, y = df[FEATURES], df[TARGET]

    # Chronological split: the final 20% is held out as later observations.
    split_at = int(len(df) * 0.80)
    X_train, X_test = X.iloc[:split_at], X.iloc[split_at:]
    y_train, y_test = y.iloc[:split_at], y.iloc[split_at:]

    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)
    ])

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=250, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=250, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42
        )
    }

    results = []
    best_model, best_name, best_rmse = None, None, float("inf")
    for name, estimator in candidates.items():
        pipeline = Pipeline([
            ("preprocess", preprocessor),
            ("regressor", estimator)
        ])
        pipeline.fit(X_train, y_train)
        predictions = np.maximum(pipeline.predict(X_test), 0)
        mae = mean_absolute_error(y_test, predictions)
        rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
        r2 = r2_score(y_test, predictions)
        results.append({
            "model": name, "MAE": float(mae),
            "RMSE": rmse, "R2": float(r2)
        })
        print(f"\n{name}\nMAE: {mae:.2f}\nRMSE: {rmse:.2f}\nR2: {r2:.4f}")
        if rmse < best_rmse:
            best_model, best_name, best_rmse = pipeline, name, rmse

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)

    report = {
        "project": "Bike Rental Demand Prediction",
        "target": TARGET,
        "best_model": best_name,
        "dataset_rows_after_duplicate_removal": int(len(df)),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "null_values_in_required_columns": 0,
        "features": FEATURES,
        "results": results
    }
    REPORT_PATH.write_text(json.dumps(report, indent=4), encoding="utf-8")
    print(f"\nBest model: {best_name}")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved metrics: {REPORT_PATH}")

if __name__ == "__main__":
    main()
