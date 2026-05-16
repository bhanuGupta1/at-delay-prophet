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
