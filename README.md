# AT Delay Prophet 🚌

**A real-time bus delay prediction engine built on Auckland Transport's live GTFS-RT API.**

---

## Motivation

Auckland Transport manages between **67 and 144 disruptions every day**, and according to the New Zealand Auditor-General's May 2025 report, AT's systems for handling unplanned disruptions remain largely manual — operators lack tools that can tell them *in advance* which routes are about to cascade into delays.

This project directly attacks that gap. Using AT's live GTFS-Realtime feed (updated every 30 seconds), this system predicts arrival delays at the stop level, explains *why* a delay is happening, and visualises it on a live map.

---

## Architecture

```
AT GTFS-RT API (every 30s)
        │
        ▼
  pipeline.py          ← polls TripUpdates, VehiclePositions, ServiceAlerts
        │
        ▼
  SQLite (at_delays.db)
        │
        ▼
  features.py          ← rolling delays, weather (Open-Meteo), time features
        │
        ├──▶ XGBoost + SHAP      ← explainable baseline (Week 3)
        └──▶ LSTM (PyTorch)      ← sequence model (Week 4)
                │
                ▼
        Streamlit Dashboard      ← live map + SHAP waterfall charts (Week 5)
```

---

## Features

| Category | Features |
|---|---|
| **Time** | hour of day, day of week, is_weekend, is_peak_am, is_peak_pm |
| **Delay history** | rolling mean (15 min), rolling mean (1 hr), lag-1 delay |
| **Weather** | temperature, precipitation, wind speed, rain (via Open-Meteo) |
| **Route** | route_id (encoded), stop_sequence |

---

## Setup

### 1. Clone and install

```bash
git clone https://github.com/yourusername/at-delay-prophet
cd at-delay-prophet
pip install -r requirements.txt
```

### 2. Get an AT API key (free)
