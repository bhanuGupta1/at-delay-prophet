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
        values_scaled = scaler.transform(values)

    df_scaled = pd.DataFrame(values_scaled, columns=INPUT_FEATURES, index=df.index)
    df_scaled["route_id"]     = df["route_id"].values
    df_scaled["arrival_delay_raw"] = df["arrival_delay"].values   # unscaled target

    for route_id, group in df_scaled.groupby("route_id"):
        group = group.reset_index(drop=True)
        feat_vals = group[INPUT_FEATURES].values

        for i in range(SEQ_LEN, len(group)):
            window = feat_vals[i - SEQ_LEN:i]
            target = group["arrival_delay_raw"].iloc[i]

            # Skip extreme outliers
            if abs(target) > 1800:
                continue

            X_list.append(window)
            y_list.append(target)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    logger.info(f"Built {len(y):,} sequences of length {SEQ_LEN}")
    return X, y, scaler


# ── Training ───────────────────────────────────────────────────────────────────

def train(db_path: str = "data/at_delays.db") -> dict:
    os.makedirs(MODEL_DIR, exist_ok=True)
    logger.info(f"Training on: {DEVICE}")

    df     = load_and_prepare(db_path)
    X, y, scaler = build_sequences(df)

    # Chronological 80/20 split
    split  = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    train_ds = DelaySequenceDataset(X_train, y_train)
    test_ds  = DelaySequenceDataset(X_test,  y_test)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model     = DelayLSTM(input_size=len(INPUT_FEATURES)).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.HuberLoss(delta=60.0)   # robust to outlier delays

    train_losses, val_losses = [], []
    best_val_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        # Training
        model.train()
        batch_losses = []
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            batch_losses.append(loss.item())

        train_loss = np.mean(batch_losses)
        train_losses.append(train_loss)

        # Validation
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for xb, yb in test_dl:
                xb = xb.to(DEVICE)
                pred = model(xb).cpu().numpy()
                val_preds.extend(pred)
                val_targets.extend(yb.numpy())

        val_loss = mean_absolute_error(val_targets, val_preds)
        val_losses.append(val_loss)
        scheduler.step()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), LSTM_MODEL_PATH)

        if epoch % 10 == 0 or epoch == 1:
            logger.info(f"Epoch {epoch:3d}/{EPOCHS} — train_loss: {train_loss:.2f}  val_MAE: {val_loss:.1f}s")

    # Final evaluation on best checkpoint
    model.load_state_dict(torch.load(LSTM_MODEL_PATH, map_location=DEVICE))
    model.eval()
    final_preds, final_targets = [], []
    with torch.no_grad():
        for xb, yb in test_dl:
            xb = xb.to(DEVICE)
            pred = model(xb).cpu().numpy()
            final_preds.extend(pred)
            final_targets.extend(yb.numpy())

    mae  = mean_absolute_error(final_targets, final_preds)
    rmse = np.sqrt(mean_squared_error(final_targets, final_preds))
    r2   = r2_score(final_targets, final_preds)

    eval_results = {"MAE_seconds": round(float(mae), 1), "RMSE_seconds": round(float(rmse), 1), "R2": round(float(r2), 3)}

    logger.success(
        f"\n── LSTM Evaluation ─────────────────────\n"
        f"  MAE:  {mae:.1f}s ({mae/60:.1f} min)\n"
        f"  RMSE: {rmse:.1f}s ({rmse/60:.1f} min)\n"
        f"  R²:   {r2:.3f}\n"
        f"────────────────────────────────────────"
    )

    # Save scaler + metadata
    np.save(SCALER_PATH, {
        "mean": scaler.mean_, "scale": scaler.scale_,
        "features": INPUT_FEATURES, "seq_len": SEQ_LEN,
    })

    # Training curve
    plt.figure(figsize=(9, 4))
    plt.plot(train_losses, label="Train loss (Huber)")
    plt.plot(val_losses, label="Val MAE (seconds)", linestyle="--")
    plt.xlabel("Epoch")
    plt.title("AT Delay Prophet — LSTM Training Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "lstm_training_curve.png"), dpi=150)
    plt.close()
    logger.info("Training curve saved to models/lstm_training_curve.png")

    return eval_results


# ── Model comparison ───────────────────────────────────────────────────────────

def compare_models():
    """Print and save a side-by-side comparison of XGBoost vs LSTM."""
    xgb_path  = os.path.join(MODEL_DIR, "evaluation.json")
    lstm_path = os.path.join(MODEL_DIR, "evaluation_lstm.json")

    results = {}
    if os.path.exists(xgb_path):
        with open(xgb_path) as f:
            results["XGBoost"] = json.load(f)
    if os.path.exists(lstm_path):
        with open(lstm_path) as f:
            results["LSTM"] = json.load(f)

    if not results:
        logger.warning("No evaluation files found. Train both models first.")
        return

    print("\n" + "═" * 52)
    print("  Model Comparison — AT Delay Prophet")
    print("═" * 52)
    print(f"  {'Metric':<20} {'XGBoost':>12} {'LSTM':>12}")
    print("─" * 52)

    for metric in ["MAE_seconds", "RMSE_seconds", "R2"]:
        label = {"MAE_seconds": "MAE (seconds)", "RMSE_seconds": "RMSE (seconds)", "R2": "R²"}[metric]
        xgb_v  = results.get("XGBoost", {}).get(metric, "—")
        lstm_v = results.get("LSTM",    {}).get(metric, "—")
        xgb_s  = f"{xgb_v:.1f}" if isinstance(xgb_v, float) else str(xgb_v)
        lstm_s = f"{lstm_v:.1f}" if isinstance(lstm_v, float) else str(lstm_v)
        print(f"  {label:<20} {xgb_s:>12} {lstm_s:>12}")

    print("═" * 52)
    print()
    print("  Key insight:")
    print("  XGBoost → faster to train, more explainable (SHAP),")
    print("            best for operations teams.")
    print("  LSTM    → captures temporal patterns across stops,")
    print("            better for 30–60 min horizon predictions.")
    print()

    with open(COMPARE_PATH, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Comparison saved to {COMPARE_PATH}")

    # Bar chart
    if len(results) == 2:
        fig, axes = plt.subplots(1, 3, figsize=(10, 4))
        metrics   = ["MAE_seconds", "RMSE_seconds", "R2"]
        labels    = ["MAE (s)", "RMSE (s)", "R²"]
        colors    = ["#3b82f6", "#f97316"]
        models    = list(results.keys())

        for ax, metric, label in zip(axes, metrics, labels):
            vals = [results[m].get(metric, 0) for m in models]
            bars = ax.bar(models, vals, color=colors)
            ax.set_title(label, fontsize=12)
            ax.bar_label(bars, fmt="%.2f", padding=3)
            ax.set_ylim(0, max(vals) * 1.25 if max(vals) > 0 else 1)

        plt.suptitle("AT Delay Prophet — Model Comparison", fontsize=13, y=1.02)
        plt.tight_layout()
        plt.savefig(COMPARE_PLOT, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Comparison chart saved to {COMPARE_PLOT}")


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train the AT Delay Prophet LSTM model")
    parser.add_argument("--db",      default="data/at_delays.db", help="SQLite database path")
    parser.add_argument("--compare", action="store_true",         help="Compare LSTM vs XGBoost metrics")
    args = parser.parse_args()

    if args.compare:
        compare_models()
    else:
        eval_results = train(db_path=args.db)
        with open(os.path.join(MODEL_DIR, "evaluation_lstm.json"), "w") as f:
            json.dump(eval_results, f)
        compare_models()
