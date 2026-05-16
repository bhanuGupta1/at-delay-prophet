"""
pipeline.py — AT Delay Prophet
─────────────────────────────────────────────────────────────────────────────
Polls Auckland Transport's GTFS-RT feeds every 30 seconds and stores
trip updates, vehicle positions, and service alerts to SQLite.

Usage
-----
  # Run once (useful for testing):
  python pipeline.py --once

  # Run continuously (default, Ctrl+C to stop):
  python pipeline.py

  # Change poll interval (seconds):
  python pipeline.py --interval 60

Environment variables
---------------------
  AT_API_KEY   — your AT Developer Portal key (required)
  DB_PATH      — path to SQLite file (default: data/at_delays.db)

Getting an API key
------------------
  1. Go to https://dev-portal.at.govt.nz
  2. Sign up for a free account
  3. Subscribe to the "Public Transport" product
  4. Copy your primary key into a .env file:
       AT_API_KEY=your_key_here
"""

import os
import time
import argparse
from datetime import datetime, timezone

import requests
from dotenv import load_dotenv
from loguru import logger

from database import TripUpdate, VehiclePosition, ServiceAlert, init_db, get_session

load_dotenv()

# ── Constants ────────────────────────────────────────────────────────────────
# AT's Realtime Compat API returns JSON (not protobuf)

AT_BASE_URL = "https://api.at.govt.nz/realtime/legacy"

FEEDS = {
    "trip_updates":      f"{AT_BASE_URL}/tripupdates",
    "vehicle_positions": f"{AT_BASE_URL}/vehiclelocations",
    "service_alerts":    f"{AT_BASE_URL}/servicealerts",
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_headers() -> dict:
    api_key = os.getenv("AT_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "AT_API_KEY is not set. "
            "Create a .env file with AT_API_KEY=your_key_here\n"
            "Get a free key at https://dev-portal.at.govt.nz"
        )
    return {"Ocp-Apim-Subscription-Key": api_key}


def _fetch_feed(url: str) -> list:
    """Download AT's JSON feed and return the list of entities."""
    response = requests.get(url, headers=_get_headers(), timeout=15)
