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

1. Go to [https://dev-portal.at.govt.nz](https://dev-portal.at.govt.nz)
2. Sign up for a free account
3. Subscribe to the **Public Transport** product
4. Copy your primary subscription key

### 3. Create `.env`

```
AT_API_KEY=your_key_here
DB_PATH=data/at_delays.db
```

### 4. Start collecting data

```bash
# Test with a single poll first
python pipeline.py --once

# Then run continuously (leave this running for 2+ weeks before modelling)
python pipeline.py --interval 30
```

---

## Project Timeline

| Week | Focus | Files |
|---|---|---|
| 1 | Data collection | `pipeline.py`, `database.py` |
| 2 | Feature engineering | `features.py` |
| 3 | XGBoost baseline + SHAP | `notebooks/03_xgboost.ipynb` |
| 4 | LSTM in PyTorch | `notebooks/04_lstm.ipynb` |
| 5 | Streamlit dashboard | `dashboard/app.py` |
| 6 | Write-up + demo video | `README.md`, Loom link |

---

## Why this matters

> *"Real-time prediction of bus delays using GTFS-RT data is an active research problem in transit agencies worldwide. The combination of short-horizon gradient boosting with longer-horizon sequence models is the current state-of-the-art approach (Zhang et al., 2024; Liu et al., 2025)."*

Most students use Kaggle datasets. This project runs on **live production data** from Auckland's actual bus network — the same data AT's operations centre sees in real time.

---

## Data Sources

- **AT GTFS-RT** — [dev-portal.at.govt.nz](https://dev-portal.at.govt.nz) (free, requires API key)
- **Open-Meteo** — [open-meteo.com](https://open-meteo.com) (free, no key required)
- **AT GTFS static** — [at.govt.nz/about-at/at-data](https://at.govt.nz/about-at/at-data) (free, no key required)

---

## References

- New Zealand Auditor-General (2025). *Auckland Transport's management of disruptions to public transport services.* Wellington: Office of the Auditor-General.
- Zhang, Y. et al. (2024). *Graph-enhanced LSTM for real-time bus delay prediction using GTFS-RT.* Transportation Research Part C.
- Liu, H. et al. (2025). *Explainable delay forecasting for urban transit using XGBoost-SHAP.* IEEE Transactions on Intelligent Transportation Systems.
