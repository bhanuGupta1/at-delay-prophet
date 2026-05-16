"""
lstm_model.py — AT Delay Prophet
─────────────────────────────────────────────────────────────────────────────
PyTorch LSTM that treats each route's delay history as a time series.

The key idea: instead of predicting delay at a single point in time,
the LSTM sees the last N readings and learns temporal patterns —
e.g. "this route has been getting progressively later for 20 minutes,
so the next stop will be even later."

Usage
-----
    python lstm_model.py                  # train + evaluate
    python lstm_model.py --compare        # compare LSTM vs XGBoost side-by-side

Architecture
------------
    Input:  sequence of [delay, hour, is_peak, precipitation] over last 12 polls
    LSTM:   2 layers, hidden_size=64
    Output: single scalar (predicted arrival delay in seconds)
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from loguru import logger

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

MODEL_DIR       = "models"
LSTM_MODEL_PATH = os.path.join(MODEL_DIR, "lstm_delay_model.pt")
SCALER_PATH     = os.path.join(MODEL_DIR, "lstm_scaler.npy")
COMPARE_PATH    = os.path.join(MODEL_DIR, "model_comparison.json")
COMPARE_PLOT    = os.path.join(MODEL_DIR, "model_comparison.png")

# ── Hyperparameters ────────────────────────────────────────────────────────────

SEQ_LEN     = 12     # look back 12 polls (~6 min at 30s intervals, ~1hr at 5min)
HIDDEN_SIZE = 64
NUM_LAYERS  = 2
DROPOUT     = 0.2
BATCH_SIZE  = 256
EPOCHS      = 40
LR          = 1e-3
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

INPUT_FEATURES = ["arrival_delay", "hour_of_day", "is_peak_am", "is_peak_pm",
                  "precipitation", "rolling_delay_15m"]


# ── Dataset ────────────────────────────────────────────────────────────────────

class DelaySequenceDataset(Dataset):
    """
    For each row t, the input is a window of SEQ_LEN rows ending at t-1,
    and the target is the arrival_delay at row t.
    """
    def __init__(self, sequences: np.ndarray, targets: np.ndarray):
        self.X = torch.FloatTensor(sequences)
        self.y = torch.FloatTensor(targets)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ── Model ──────────────────────────────────────────────────────────────────────

class DelayLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = HIDDEN_SIZE,
                 num_layers: int = NUM_LAYERS, dropout: float = DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        # x: (batch, seq_len, input_size)
        out, _ = self.lstm(x)
        last    = out[:, -1, :]    # take the last timestep
        return self.head(last).squeeze(-1)


# ── Data loading & windowing ───────────────────────────────────────────────────

def load_and_prepare(db_path: str = "data/at_delays.db"):
    import sqlalchemy
    engine = sqlalchemy.create_engine(f"sqlite:///{db_path}")

    df = pd.read_sql(
        "SELECT * FROM trip_updates WHERE arrival_delay IS NOT NULL",
        engine, parse_dates=["collected_at"]
    ).sort_values(["route_id", "collected_at"])

    dt = df["collected_at"]
    df["hour_of_day"]  = dt.dt.hour
    df["is_peak_am"]   = dt.dt.hour.between(7, 9).astype(float)
    df["is_peak_pm"]   = dt.dt.hour.between(16, 18).astype(float)

    # Rolling delay as additional context
    rolling = []
    for _, group in df.groupby("route_id"):
        idx = group.set_index("collected_at")["arrival_delay"]
        rolling.append(idx.rolling("15min", min_periods=1).mean().values)
    df["rolling_delay_15m"] = np.concatenate(rolling)

    # Precipitation: zero if not present
    if "precipitation" not in df.columns:
        df["precipitation"] = 0.0

    df = df.dropna(subset=INPUT_FEATURES)
    logger.info(f"Loaded {len(df):,} rows for LSTM training")
    return df


def build_sequences(df: pd.DataFrame, scaler: StandardScaler = None):
    """
    Build sliding windows per route.
    Returns (sequences, targets, fitted_scaler).
    """
    X_list, y_list = [], []

    # Fit scaler on all data
    values = df[INPUT_FEATURES].values.astype(np.float32)
    if scaler is None:
        scaler = StandardScaler()
        values_scaled = scaler.fit_transform(values)
    else:
