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
