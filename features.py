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
