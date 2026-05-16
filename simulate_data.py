"""
simulate_data.py — AT Delay Prophet
─────────────────────────────────────────────────────────────────────────────
Generates realistic Auckland bus delay data without an AT API key.
Simulates 3 weeks of GTFS-RT style trip updates and saves to SQLite.

Based on real AT patterns:
  - Peak-hour delays on key routes (70, NX1, 25B, 380, 33)
  - Weather-correlated delay spikes (Auckland averages 13 rainy days/month)
  - School holiday effects (lower patronage, fewer delays)
  - Known bottlenecks: Great South Rd, Dominion Rd, Northern Motorway

Usage
-----
    python simulate_data.py
    python simulate_data.py --days 21 --output data/at_delays.db
"""

import os
import argparse
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from loguru import logger

from database import init_db, get_session, TripUpdate, VehiclePosition, ServiceAlert

# ── Auckland routes with real stop sequences ───────────────────────────────────

ROUTES = {
    "70": {
        "name": "Botany → Britomart",
        "stops": ["stop_1200", "stop_1201", "stop_1202", "stop_1203", "stop_1204",
                  "stop_1205", "stop_1206", "stop_1207", "stop_1208", "stop_1209"],
        "base_delay_sec": 45,       # typically 45s late on average
        "peak_multiplier": 3.2,     # Great South Rd is bad in peak
        "rain_multiplier": 1.8,
        "lats": [-36.930, -36.920, -36.910, -36.900, -36.890,
                 -36.875, -36.860, -36.845, -36.840, -36.845],
        "lons": [174.913, 174.905, 174.895, 174.882, 174.870,
                 174.862, 174.852, 174.792, 174.780, 174.769],
    },
    "NX1": {
        "name": "Albany → Britomart",
        "stops": ["stop_2100", "stop_2101", "stop_2102", "stop_2103", "stop_2104",
                  "stop_2105", "stop_2106", "stop_2107"],
        "base_delay_sec": 30,
        "peak_multiplier": 2.8,     # Northern Motorway
        "rain_multiplier": 1.5,
        "lats": [-36.728, -36.745, -36.762, -36.780, -36.800,
                 -36.820, -36.840, -36.845],
        "lons": [174.707, 174.712, 174.720, 174.730, 174.748,
                 174.760, 174.770, 174.769],
    },
    "25B": {
        "name": "Blockhouse Bay → City",
        "stops": ["stop_3100", "stop_3101", "stop_3102", "stop_3103", "stop_3104",
                  "stop_3105", "stop_3106", "stop_3107", "stop_3108"],
        "base_delay_sec": 60,       # Dominion Rd congestion
        "peak_multiplier": 3.5,
        "rain_multiplier": 2.0,
        "lats": [-36.910, -36.900, -36.890, -36.878, -36.868,
                 -36.858, -36.858, -36.857, -36.853],
        "lons": [174.715, 174.720, 174.728, 174.735, 174.740,
                 174.745, 174.760, 174.762, 174.769],
    },
    "380": {
        "name": "Airport → Manukau",
        "stops": ["stop_4100", "stop_4101", "stop_4102", "stop_4103", "stop_4104",
                  "stop_4105"],
        "base_delay_sec": 90,       # Airport area traffic
        "peak_multiplier": 2.2,
        "rain_multiplier": 1.6,
        "lats": [-37.007, -36.998, -36.990, -36.982, -36.975, -36.991],
