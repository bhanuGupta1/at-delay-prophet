"""
dashboard/app.py — AT Delay Prophet
─────────────────────────────────────────────────────────────────────────────
Streamlit dashboard: live Auckland bus delay map + SHAP explainability.

Run with:
    streamlit run dashboard/app.py

Features:
  • Live-updating Auckland map coloured by predicted delay
  • Route selector + manual controls for time/weather
  • SHAP waterfall chart explaining each prediction
  • Recent delay trend chart per route
  • Model evaluation metrics card
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pydeck as pdk
from datetime import datetime

# ── Page config ────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AT Delay Prophet",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Auckland routes metadata (mirrors simulate_data.py) ───────────────────────

ROUTES = {
    "70":  {"name": "Route 70 — Botany → Britomart",  "encoded": 0,
            "stops": ["stop_1200","stop_1201","stop_1202","stop_1203","stop_1204",
                      "stop_1205","stop_1206","stop_1207","stop_1208","stop_1209"],
            "lats": [-36.930,-36.920,-36.910,-36.900,-36.890,-36.875,-36.860,-36.845,-36.840,-36.845],
            "lons": [174.913,174.905,174.895,174.882,174.870,174.862,174.852,174.792,174.780,174.769]},
    "NX1": {"name": "Route NX1 — Albany → Britomart", "encoded": 1,
            "stops": ["stop_2100","stop_2101","stop_2102","stop_2103","stop_2104","stop_2105","stop_2106","stop_2107"],
            "lats": [-36.728,-36.745,-36.762,-36.780,-36.800,-36.820,-36.840,-36.845],
            "lons": [174.707,174.712,174.720,174.730,174.748,174.760,174.770,174.769]},
    "25B": {"name": "Route 25B — Blockhouse Bay → City", "encoded": 2,
            "stops": ["stop_3100","stop_3101","stop_3102","stop_3103","stop_3104","stop_3105","stop_3106","stop_3107","stop_3108"],
            "lats": [-36.910,-36.900,-36.890,-36.878,-36.868,-36.858,-36.858,-36.857,-36.853],
            "lons": [174.715,174.720,174.728,174.735,174.740,174.745,174.760,174.762,174.769]},
    "380": {"name": "Route 380 — Airport → Manukau",   "encoded": 3,
            "stops": ["stop_4100","stop_4101","stop_4102","stop_4103","stop_4104","stop_4105"],
            "lats": [-37.007,-36.998,-36.990,-36.982,-36.975,-36.991],
            "lons": [174.782,174.795,174.808,174.820,174.835,174.863]},
    "33":  {"name": "Route 33 — New Lynn → Britomart", "encoded": 4,
            "stops": ["stop_5100","stop_5101","stop_5102","stop_5103","stop_5104","stop_5105","stop_5106"],
            "lats": [-36.906,-36.895,-36.883,-36.872,-36.862,-36.858,-36.852],
            "lons": [174.686,174.700,174.718,174.730,174.745,174.758,174.769]},
}


def delay_color(delay_sec: float) -> list[int]:
    """RGBA colour: green (on time) → yellow → red (very late)."""
    if delay_sec <= 30:
        return [34, 197, 94, 200]    # green
    elif delay_sec <= 120:
        return [250, 204, 21, 200]   # yellow
    elif delay_sec <= 300:
        return [249, 115, 22, 200]   # orange
    else:
        return [239, 68, 68, 200]    # red


def fmt_delay(sec: float) -> str:
    if sec < 0:
        return f"{abs(int(sec))}s early"
    m, s = divmod(int(sec), 60)
    return f"{m}m {s}s late" if m > 0 else f"{s}s late"


