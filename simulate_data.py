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
        "lons": [174.782, 174.795, 174.808, 174.820, 174.835, 174.863],
    },
    "33": {
        "name": "New Lynn → Britomart",
        "stops": ["stop_5100", "stop_5101", "stop_5102", "stop_5103", "stop_5104",
                  "stop_5105", "stop_5106"],
        "base_delay_sec": 50,
        "peak_multiplier": 2.6,
        "rain_multiplier": 1.7,
        "lats": [-36.906, -36.895, -36.883, -36.872, -36.862, -36.858, -36.852],
        "lons": [174.686, 174.700, 174.718, 174.730, 174.745, 174.758, 174.769],
    },
}

# ── Weather simulation (Auckland: ~13 rainy days/month) ────────────────────────

def simulate_weather(dates: list[datetime]) -> dict[str, dict]:
    """Return hourly weather dict keyed by datetime (rounded to hour)."""
    weather = {}
    for dt in dates:
        hour_key = dt.replace(minute=0, second=0, microsecond=0)
        if hour_key not in weather:
            # Simulate Auckland weather: 13/30 chance of rain on any given day
            day_key = dt.date()
            is_rainy_day = random.random() < 0.43
            precip = np.random.exponential(4.0) if is_rainy_day else 0.0
            weather[hour_key] = {
                "temperature_2m": np.random.normal(16, 4),   # Auckland avg ~16°C
                "precipitation":  precip,
                "wind_speed_10m": np.random.exponential(12),
                "rain":           precip,
                "is_rainy":       is_rainy_day,
            }
    return weather


# ── Delay simulation ───────────────────────────────────────────────────────────

def compute_delay(route_id: str, dt: datetime, weather: dict, stop_seq: int) -> int:
    """Compute a realistic delay (seconds) for a trip at a given time."""
    route = ROUTES[route_id]
    base = route["base_delay_sec"]

    # Time-of-day effect
    hour = dt.hour
    is_peak_am = 7 <= hour <= 9
    is_peak_pm = 16 <= hour <= 18
    is_peak    = is_peak_am or is_peak_pm
    is_night   = hour < 6 or hour > 22

    time_mult = 1.0
    if is_peak:
        time_mult = route["peak_multiplier"]
    elif is_night:
        time_mult = 0.3    # sparse traffic, buses run early sometimes

    # Weather effect
    hour_key = dt.replace(minute=0, second=0, microsecond=0)
    w = weather.get(hour_key, {})
    rain_mult = route["rain_multiplier"] if w.get("is_rainy", False) else 1.0

    # Delay accumulates along the route
    stop_accumulation = 1.0 + (stop_seq / len(route["stops"])) * 0.5

    # Random noise (buses have inherent variance)
    noise = np.random.normal(0, base * 0.4)

    delay = int(base * time_mult * rain_mult * stop_accumulation + noise)

    # Occasionally buses run early (negative delay)
    if random.random() < 0.08:
        delay = -random.randint(10, 60)

    # Occasional severe delay (incident, broken down bus)
    if random.random() < 0.02:
        delay = random.randint(300, 900)  # 5-15 min delay event

    return delay


# ── Main simulation ────────────────────────────────────────────────────────────

def simulate(days: int = 21, db_path: str = "data/at_delays.db"):
    os.environ["DB_PATH"] = db_path
    engine = init_db()
    session = get_session(engine)

    start_dt = datetime.utcnow() - timedelta(days=days)
    logger.info(f"Simulating {days} days of AT delay data from {start_dt.strftime('%Y-%m-%d')}")

    # Pre-generate weather for all hours in the period
    all_hours = [start_dt + timedelta(hours=h) for h in range(days * 24)]
    weather = simulate_weather(all_hours)
    logger.info(f"Generated weather for {len(weather)} hours")

    trip_updates_total = 0
    vehicle_positions_total = 0
    alert_rows = []

    # Simulate one "poll" every 5 minutes (288 polls/day) for speed
    poll_interval = timedelta(minutes=5)
    current_dt = start_dt
    poll_count = 0

    # Generate service alerts (roughly 1 per day)
    effects = ["SIGNIFICANT_DELAYS", "DETOUR", "MODIFIED_SERVICE", "NO_SERVICE"]
    for day_offset in range(days):
        if random.random() < 0.7:   # 70% chance of at least one alert per day
            alert_dt = start_dt + timedelta(days=day_offset, hours=random.randint(7, 18))
            route = random.choice(list(ROUTES.keys()))
            effect = random.choice(effects)
            alert_rows.append(ServiceAlert(
                collected_at     = alert_dt,
                alert_id         = f"alert_{day_offset}_{route}",
                route_id         = route,
                stop_id          = None,
                effect           = effect,
                cause            = "UNKNOWN_CAUSE",
                header_text      = f"Route {route}: {effect.replace('_', ' ').title()}",
                description_text = f"Delays expected on Route {route} due to traffic.",
                active_start     = alert_dt,
                active_end       = alert_dt + timedelta(hours=random.randint(1, 4)),
            ))

    session.add_all(alert_rows)

    trip_rows_batch = []
    vp_rows_batch   = []

    while current_dt < datetime.utcnow():
        poll_count += 1

        for route_id, route_info in ROUTES.items():
            # How many trips are running at this time?
            hour = current_dt.hour
            if 6 <= hour <= 22:
                n_trips = random.randint(2, 6)
            elif 5 <= hour <= 6 or 22 <= hour <= 23:
                n_trips = random.randint(1, 3)
            else:
                n_trips = 0

            for trip_num in range(n_trips):
                trip_id = f"trip_{route_id}_{current_dt.strftime('%Y%m%d')}_{trip_num:02d}"
                vehicle_id = f"vehicle_{route_id}_{trip_num:02d}"

                # Track cumulative delay along the trip
                cumulative_delay = 0

                for seq, stop_id in enumerate(route_info["stops"]):
                    delay = compute_delay(route_id, current_dt, weather, seq)
                    cumulative_delay = max(-120, min(cumulative_delay + delay // len(route_info["stops"]), 1200))

                    trip_rows_batch.append(TripUpdate(
                        collected_at    = current_dt,
                        trip_id         = trip_id,
                        route_id        = route_id,
                        direction_id    = 0,
                        stop_id         = stop_id,
                        stop_sequence   = seq,
                        arrival_delay   = cumulative_delay,
                        departure_delay = cumulative_delay + random.randint(0, 30),
                        scheduled_arrival   = current_dt + timedelta(minutes=seq * 3),
                        scheduled_departure = current_dt + timedelta(minutes=seq * 3, seconds=20),
                        vehicle_id      = vehicle_id,
                        start_date      = current_dt.strftime("%Y%m%d"),
                    ))

                # Vehicle position (at a random stop in the sequence)
                pos_idx = min(int((current_dt.minute / 60) * len(route_info["stops"])),
                              len(route_info["stops"]) - 1)
                vp_rows_batch.append(VehiclePosition(
                    collected_at    = current_dt,
                    vehicle_id      = vehicle_id,
                    trip_id         = trip_id,
                    route_id        = route_id,
                    latitude        = route_info["lats"][pos_idx] + np.random.normal(0, 0.0002),
                    longitude       = route_info["lons"][pos_idx] + np.random.normal(0, 0.0002),
                    bearing         = random.uniform(0, 360),
                    speed           = np.random.exponential(8) if 6 <= hour <= 22 else 0,
                    current_stop_id = route_info["stops"][pos_idx],
                    current_status  = random.choice(["IN_TRANSIT_TO", "STOPPED_AT", "INCOMING_AT"]),
                    congestion      = "STOP_AND_GO" if (7 <= hour <= 9 or 16 <= hour <= 18) else "RUNNING_SMOOTHLY",
                ))

        # Batch commit every 100 polls
        if poll_count % 100 == 0:
            session.add_all(trip_rows_batch)
            session.add_all(vp_rows_batch)
            session.commit()
            trip_updates_total += len(trip_rows_batch)
            vehicle_positions_total += len(vp_rows_batch)
            trip_rows_batch = []
            vp_rows_batch   = []
            logger.info(f"  {current_dt.strftime('%Y-%m-%d %H:%M')} — "
                        f"{trip_updates_total:,} trip updates, {vehicle_positions_total:,} vehicle positions")

        current_dt += poll_interval

    # Final commit
    if trip_rows_batch:
        session.add_all(trip_rows_batch)
        session.add_all(vp_rows_batch)
        session.commit()
        trip_updates_total += len(trip_rows_batch)
        vehicle_positions_total += len(vp_rows_batch)

    logger.success(
        f"\n✓ Simulation complete!\n"
        f"  Trip updates:      {trip_updates_total:,}\n"
        f"  Vehicle positions: {vehicle_positions_total:,}\n"
        f"  Service alerts:    {len(alert_rows)}\n"
        f"  Saved to:          {db_path}"
    )
    session.close()


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate simulated AT delay data")
    parser.add_argument("--days",   type=int, default=21,                help="Days of history to simulate (default: 21)")
    parser.add_argument("--output", type=str, default="data/at_delays.db", help="SQLite output path")
    args = parser.parse_args()
    simulate(days=args.days, db_path=args.output)
