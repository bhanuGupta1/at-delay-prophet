"""
features.py — AT Delay Prophet
─────────────────────────────────────────────────────────────────────────────
Turns raw trip-update rows (from SQLite) into a modelling-ready feature
DataFrame.

Run this after you've collected at least 2 weeks of data:
    python features.py --output data/features.parquet

Features built
--------------
  Time features:
    hour_of_day, day_of_week, is_weekend, is_peak_am, is_peak_pm

  Delay history (per route):
    rolling_delay_15m   — mean delay in past 15 min on this route
    rolling_delay_1h    — mean delay in past 1 hour on this route
    lag_1_delay         — delay at the same stop 30s ago (last poll)

  Weather (from Open-Meteo, free):
    temperature_2m, precipitation, wind_speed_10m, rain

  Route-level:
    route_id_encoded    — label-encoded route id

  Target:
    arrival_delay_seconds  — what we're predicting
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from loguru import logger

try:
    import openmeteo_requests
    import requests_cache
    from retry_requests import retry
    WEATHER_AVAILABLE = True
except ImportError:
    WEATHER_AVAILABLE = False
    logger.warning("Open-Meteo packages not installed. Weather features will be skipped.")

from database import get_engine, TripUpdate
from sqlalchemy import select

# Auckland coordinates
AUCKLAND_LAT = -36.8509
AUCKLAND_LON = 174.7645


# ── Load data from DB ─────────────────────────────────────────────────────────

def load_trip_updates(start_date: datetime = None, end_date: datetime = None) -> pd.DataFrame:
    """Load trip update rows from SQLite into a DataFrame."""
    engine = get_engine()
    query = "SELECT * FROM trip_updates"
    conditions = []
    if start_date:
        conditions.append(f"collected_at >= '{start_date.isoformat()}'")
    if end_date:
        conditions.append(f"collected_at <= '{end_date.isoformat()}'")
    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    df = pd.read_sql(query, engine, parse_dates=["collected_at", "scheduled_arrival", "scheduled_departure"])
    logger.info(f"Loaded {len(df):,} trip update rows")
    return df


# ── Time features ─────────────────────────────────────────────────────────────

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    dt = df["collected_at"]

    df["hour_of_day"]  = dt.dt.hour
    df["day_of_week"]  = dt.dt.dayofweek      # 0=Mon, 6=Sun
    df["is_weekend"]   = (df["day_of_week"] >= 5).astype(int)
    df["month"]        = dt.dt.month

    # Auckland peak hours: AM 7-9, PM 16-18
    df["is_peak_am"]   = dt.dt.hour.between(7, 9).astype(int)
    df["is_peak_pm"]   = dt.dt.hour.between(16, 18).astype(int)
    df["is_peak"]      = ((df["is_peak_am"] == 1) | (df["is_peak_pm"] == 1)).astype(int)

    return df


# ── Rolling delay features ────────────────────────────────────────────────────

def add_rolling_delay_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each row, compute the rolling mean arrival delay for that route
    over the preceding 15 minutes and 1 hour.

    This is the most predictive single feature for short-horizon delay forecasting.
    """
    df = df.copy().sort_values("collected_at")

    def rolling_mean(group: pd.DataFrame, window_minutes: int) -> pd.Series:
        window = f"{window_minutes}min"
        return (
            group.set_index("collected_at")["arrival_delay"]
            .rolling(window, min_periods=1)
            .mean()
            .reset_index(drop=True)
        )

    logger.info("Computing rolling delay features (this may take a minute)...")

    results_15m = []
    results_1h  = []

    for route_id, group in df.groupby("route_id"):
        results_15m.append(rolling_mean(group, 15))
        results_1h.append(rolling_mean(group, 60))

    df["rolling_delay_15m"] = pd.concat(results_15m).values
    df["rolling_delay_1h"]  = pd.concat(results_1h).values

    # Lag feature: previous poll's delay for same route + stop
    df = df.sort_values(["route_id", "stop_id", "collected_at"])
    df["lag_1_delay"] = df.groupby(["route_id", "stop_id"])["arrival_delay"].shift(1)

    return df


# ── Weather features ──────────────────────────────────────────────────────────

def fetch_weather_for_period(start_date: datetime, end_date: datetime) -> pd.DataFrame:
    """
    Fetch hourly historical weather for Auckland from Open-Meteo (free, no key).
    Returns a DataFrame indexed by hour with temperature, precipitation, wind, rain.
    """
    if not WEATHER_AVAILABLE:
        logger.warning("Skipping weather features (packages not installed)")
        return pd.DataFrame()

    cache_session = requests_cache.CachedSession(".weather_cache", expire_after=3600)
    retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    openmeteo = openmeteo_requests.Client(session=retry_session)

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude":  AUCKLAND_LAT,
        "longitude": AUCKLAND_LON,
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date":   end_date.strftime("%Y-%m-%d"),
        "hourly": ["temperature_2m", "precipitation", "wind_speed_10m", "rain"],
        "timezone": "Pacific/Auckland",
    }

    responses = openmeteo.weather_api(url, params=params)
    response = responses[0]
    hourly = response.Hourly()

    weather_df = pd.DataFrame({
        "datetime":       pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s"),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s"),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left",
        ),
        "temperature_2m":  hourly.Variables(0).ValuesAsNumpy(),
        "precipitation":   hourly.Variables(1).ValuesAsNumpy(),
        "wind_speed_10m":  hourly.Variables(2).ValuesAsNumpy(),
        "rain":            hourly.Variables(3).ValuesAsNumpy(),
    })

    logger.info(f"Fetched weather data: {len(weather_df)} hourly rows")
    return weather_df


def add_weather_features(df: pd.DataFrame, weather_df: pd.DataFrame) -> pd.DataFrame:
    """Merge hourly weather into trip updates by rounding timestamps to the hour."""
    if weather_df.empty:
        return df

    df = df.copy()
    df["hour_key"] = df["collected_at"].dt.floor("h")
    weather_df = weather_df.rename(columns={"datetime": "hour_key"})

    df = df.merge(weather_df, on="hour_key", how="left")
    df = df.drop(columns=["hour_key"])
    return df


# ── Route encoding ────────────────────────────────────────────────────────────

def encode_routes(df: pd.DataFrame) -> pd.DataFrame:
    """Label-encode route_id. Saves the mapping for inference use."""
    df = df.copy()
    route_codes = df["route_id"].astype("category")
    df["route_id_encoded"] = route_codes.cat.codes

    mapping = dict(enumerate(route_codes.cat.categories))
    pd.Series(mapping).to_csv("data/route_id_mapping.csv", header=["route_id"])
    logger.info(f"Encoded {len(mapping)} unique routes")
    return df


# ── Build full feature set ────────────────────────────────────────────────────

def build_features(output_path: str = "data/features.parquet") -> pd.DataFrame:
    df = load_trip_updates()

    # Drop rows with no delay recorded
    df = df.dropna(subset=["arrival_delay"])
    logger.info(f"Rows with arrival_delay: {len(df):,}")

    df = add_time_features(df)
    df = add_rolling_delay_features(df)

    # Weather (fetch for the full date range in the dataset)
    start = df["collected_at"].min()
    end   = df["collected_at"].max()
    weather_df = fetch_weather_for_period(start, end)
    df = add_weather_features(df, weather_df)

    df = encode_routes(df)

    # Final feature columns for modelling
    feature_cols = [
        "hour_of_day", "day_of_week", "is_weekend", "is_peak_am", "is_peak_pm",
        "month", "rolling_delay_15m", "rolling_delay_1h", "lag_1_delay",
        "temperature_2m", "precipitation", "wind_speed_10m", "rain",
        "route_id_encoded", "stop_sequence",
        "arrival_delay",   # target
    ]
    available = [c for c in feature_cols if c in df.columns]
    df_out = df[available].dropna(subset=["arrival_delay", "rolling_delay_15m"])

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    df_out.to_parquet(output_path, index=False)
    logger.info(f"Feature matrix saved: {df_out.shape} → {output_path}")

    return df_out


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build feature matrix from collected AT data")
    parser.add_argument("--output", default="data/features.parquet",
                        help="Output parquet path (default: data/features.parquet)")
    args = parser.parse_args()
    build_features(args.output)
