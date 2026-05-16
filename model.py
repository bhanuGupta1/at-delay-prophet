"""
model.py — AT Delay Prophet
─────────────────────────────────────────────────────────────────────────────
Trains an XGBoost delay prediction model with SHAP explainability.
Also exposes a predict() function used by the Streamlit dashboard.

Usage
-----
    # Train and evaluate the model:
    python model.py

    # This saves:
    #   models/xgb_delay_model.json   — trained model
    #   models/feature_columns.json   — column order for inference
    #   models/evaluation.json        — MAE, RMSE, R² on test set
    #   models/shap_summary.png       — SHAP feature importance plot
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # headless for Streamlit compatibility
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import shap

from loguru import logger
warnings.filterwarnings("ignore")

MODEL_DIR  = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "xgb_delay_model.json")
COLS_PATH  = os.path.join(MODEL_DIR, "feature_columns.json")
EVAL_PATH  = os.path.join(MODEL_DIR, "evaluation.json")
SHAP_PATH  = os.path.join(MODEL_DIR, "shap_summary.png")

FEATURE_COLS = [
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "is_peak_am",
    "is_peak_pm",
    "month",
    "stop_sequence",
    "route_id_encoded",
    "rolling_delay_15m",
    "rolling_delay_1h",
    "lag_1_delay",
    "temperature_2m",
    "precipitation",
    "wind_speed_10m",
    "rain",
]

TARGET_COL = "arrival_delay"


# ── Data loading ───────────────────────────────────────────────────────────────

def load_and_engineer(db_path: str = "data/at_delays.db") -> pd.DataFrame:
    """
    Load raw trip updates from SQLite and build features on the fly.
    This mirrors features.py but is self-contained for quick training.
    """
    import sqlalchemy
    engine = sqlalchemy.create_engine(f"sqlite:///{db_path}")

    df = pd.read_sql(
        "SELECT * FROM trip_updates WHERE arrival_delay IS NOT NULL",
        engine,
        parse_dates=["collected_at"],
    )
    logger.info(f"Loaded {len(df):,} rows from {db_path}")

    # ── Time features ──
    dt = df["collected_at"]
    df["hour_of_day"] = dt.dt.hour
    df["day_of_week"] = dt.dt.dayofweek
    df["is_weekend"]  = (df["day_of_week"] >= 5).astype(int)
    df["month"]       = dt.dt.month
    df["is_peak_am"]  = dt.dt.hour.between(7, 9).astype(int)
    df["is_peak_pm"]  = dt.dt.hour.between(16, 18).astype(int)

    # ── Rolling delay features (per route) ──
    logger.info("Computing rolling delay features...")
    df = df.sort_values(["route_id", "collected_at"])

    rolling_15m = []
    rolling_1h  = []
    lag_1       = []

    for _, group in df.groupby("route_id"):
        idx = group.set_index("collected_at")["arrival_delay"]
        rolling_15m.append(idx.rolling("15min", min_periods=1).mean().values)
        rolling_1h.append(idx.rolling("60min", min_periods=1).mean().values)
        lag_1.append(group["arrival_delay"].shift(1).values)

    df["rolling_delay_15m"] = np.concatenate(rolling_15m)
    df["rolling_delay_1h"]  = np.concatenate(rolling_1h)
    df["lag_1_delay"]       = np.concatenate(lag_1)

    # ── Route encoding ──
    le = LabelEncoder()
    df["route_id_encoded"] = le.fit_transform(df["route_id"])

    # ── Weather (if available, otherwise zero-fill) ──
    for col in ["temperature_2m", "precipitation", "wind_speed_10m", "rain"]:
        if col not in df.columns:
            df[col] = 0.0

    # ── Stop sequence ──
    if "stop_sequence" not in df.columns:
        df["stop_sequence"] = 0

    df = df.dropna(subset=["rolling_delay_15m", "lag_1_delay", TARGET_COL])
    logger.info(f"Feature matrix ready: {df.shape}")
    return df, le


# ── Training ───────────────────────────────────────────────────────────────────

def train(db_path: str = "data/at_delays.db") -> dict:
    os.makedirs(MODEL_DIR, exist_ok=True)

    df, label_encoder = load_and_engineer(db_path)

    # Clamp extreme outliers (>30 min delay is likely a data artifact)
    df = df[df[TARGET_COL].between(-120, 1800)]

    X = df[FEATURE_COLS].fillna(0)
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False   # time-based split
    )
    logger.info(f"Train: {len(X_train):,} rows | Test: {len(X_test):,} rows")

    # ── XGBoost ──
    model = xgb.XGBRegressor(
        n_estimators      = 400,
        max_depth         = 6,
        learning_rate     = 0.05,
        subsample         = 0.8,
        colsample_bytree  = 0.8,
        min_child_weight  = 5,
        reg_lambda        = 1.5,
        random_state      = 42,
        n_jobs            = -1,
        early_stopping_rounds = 20,
        eval_metric       = "rmse",
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=50,
    )

    # ── Evaluation ──
    y_pred = model.predict(X_test)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)

    eval_results = {"MAE_seconds": round(mae, 1), "RMSE_seconds": round(rmse, 1), "R2": round(r2, 3)}
    logger.success(
        f"\n── Evaluation ─────────────────────\n"
        f"  MAE:  {mae:.1f}s ({mae/60:.1f} min)\n"
        f"  RMSE: {rmse:.1f}s ({rmse/60:.1f} min)\n"
        f"  R²:   {r2:.3f}\n"
        f"───────────────────────────────────"
    )

    # ── Save model ──
    model.save_model(MODEL_PATH)
    with open(COLS_PATH, "w") as f:
        json.dump(FEATURE_COLS, f)
    with open(EVAL_PATH, "w") as f:
        json.dump(eval_results, f)
    logger.info(f"Model saved to {MODEL_PATH}")

    # ── SHAP explainability ──
    logger.info("Computing SHAP values (this takes ~30 seconds)...")
    sample = X_test.sample(min(2000, len(X_test)), random_state=42)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)

    # Readable feature names for the plot
    readable_names = {
        "hour_of_day":       "Hour of Day",
        "day_of_week":       "Day of Week",
        "is_weekend":        "Weekend",
        "is_peak_am":        "AM Peak (7–9am)",
        "is_peak_pm":        "PM Peak (4–6pm)",
        "month":             "Month",
        "stop_sequence":     "Stop Sequence",
        "route_id_encoded":  "Route",
        "rolling_delay_15m": "Rolling Delay (15min)",
        "rolling_delay_1h":  "Rolling Delay (1hr)",
        "lag_1_delay":       "Previous Poll Delay",
        "temperature_2m":    "Temperature (°C)",
        "precipitation":     "Precipitation",
        "wind_speed_10m":    "Wind Speed",
        "rain":              "Rain",
    }
    sample_renamed = sample.rename(columns=readable_names)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, sample_renamed, show=False, max_display=12)
    plt.title("AT Delay Prophet — Feature Importance (SHAP)", fontsize=13, pad=12)
    plt.tight_layout()
    plt.savefig(SHAP_PATH, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"SHAP summary plot saved to {SHAP_PATH}")

    # Save SHAP explainer + sample for the dashboard
    np.save(os.path.join(MODEL_DIR, "shap_values_sample.npy"), shap_values)
    sample.to_parquet(os.path.join(MODEL_DIR, "shap_sample.parquet"), index=False)

    return eval_results


# ── Inference ──────────────────────────────────────────────────────────────────

_model_cache    = None
_explainer_cache = None

def load_model():
    global _model_cache
    if _model_cache is None:
        _model_cache = xgb.XGBRegressor()
        _model_cache.load_model(MODEL_PATH)
    return _model_cache


def load_explainer():
    global _explainer_cache
    if _explainer_cache is None:
        model = load_model()
        _explainer_cache = shap.TreeExplainer(model)
    return _explainer_cache


def predict(
    route_id_encoded: int,
    hour_of_day: int,
    day_of_week: int,
    stop_sequence: int,
    rolling_delay_15m: float,
    rolling_delay_1h: float,
    lag_1_delay: float,
    temperature_2m: float = 16.0,
    precipitation: float  = 0.0,
    wind_speed_10m: float = 10.0,
    rain: float           = 0.0,
) -> tuple[float, np.ndarray]:
    """
    Returns (predicted_delay_seconds, shap_values_array).
    Used by the Streamlit dashboard for live predictions.
    """
    model     = load_model()
    explainer = load_explainer()

    X = pd.DataFrame([{
        "hour_of_day":       hour_of_day,
        "day_of_week":       day_of_week,
        "is_weekend":        int(day_of_week >= 5),
        "is_peak_am":        int(7 <= hour_of_day <= 9),
        "is_peak_pm":        int(16 <= hour_of_day <= 18),
        "month":             pd.Timestamp.now().month,
        "stop_sequence":     stop_sequence,
        "route_id_encoded":  route_id_encoded,
        "rolling_delay_15m": rolling_delay_15m,
        "rolling_delay_1h":  rolling_delay_1h,
        "lag_1_delay":       lag_1_delay,
        "temperature_2m":    temperature_2m,
        "precipitation":     precipitation,
        "wind_speed_10m":    wind_speed_10m,
        "rain":              rain,
    }])

    pred   = float(model.predict(X)[0])
    shap_v = explainer.shap_values(X)[0]
    return pred, shap_v


def get_feature_names_readable() -> list[str]:
    return [
        "Hour of Day", "Day of Week", "Weekend", "AM Peak",
        "PM Peak", "Month", "Stop #", "Route",
        "Rolling Delay 15m", "Rolling Delay 1hr", "Prev. Delay",
        "Temperature", "Precipitation", "Wind Speed", "Rain",
    ]


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train the AT Delay Prophet XGBoost model")
    parser.add_argument("--db", default="data/at_delays.db", help="SQLite database path")
    args = parser.parse_args()
    train(db_path=args.db)
