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
    response.raise_for_status()
    data = response.json()
    # AT wraps everything in {"status": "OK", "response": {...}}
    inner = data.get("response", data)
    entities = inner.get("entity", inner.get("entities", []))
    return entities


def _ts_to_datetime(ts: int) -> datetime | None:
    """Convert a POSIX timestamp to a UTC-aware datetime (returns None if 0)."""
    if not ts:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).replace(tzinfo=None)


# ── Parsers ───────────────────────────────────────────────────────────────────
# AT's API returns JSON. Each entity is a plain dict.

def parse_trip_updates(entities: list, collected_at: datetime) -> list[TripUpdate]:
    rows = []
    for entity in entities:
        tu = entity.get("trip_update") or entity.get("tripUpdate")
        if not tu:
            continue
        trip       = tu.get("trip", {})
        vehicle_id = tu.get("vehicle", {}).get("id")

        # AT returns stop_time_update as a dict (single) or list (multiple) — normalise to list
        raw_stu = tu.get("stop_time_update") or tu.get("stopTimeUpdate") or []
        stus = [raw_stu] if isinstance(raw_stu, dict) else raw_stu
        for stu in stus:
            arrival   = stu.get("arrival",   {}) or {}
            departure = stu.get("departure", {}) or {}
            rows.append(TripUpdate(
                collected_at        = collected_at,
                trip_id             = trip.get("trip_id") or trip.get("tripId"),
                route_id            = trip.get("route_id") or trip.get("routeId"),
                direction_id        = trip.get("direction_id") or trip.get("directionId"),
                stop_id             = stu.get("stop_id") or stu.get("stopId"),
                stop_sequence       = stu.get("stop_sequence") or stu.get("stopSequence"),
                arrival_delay       = arrival.get("delay"),
                departure_delay     = departure.get("delay"),
                scheduled_arrival   = _ts_to_datetime(arrival.get("time", 0)),
                scheduled_departure = _ts_to_datetime(departure.get("time", 0)),
                vehicle_id          = vehicle_id,
                start_date          = trip.get("start_date") or trip.get("startDate"),
            ))
    return rows


def parse_vehicle_positions(entities: list, collected_at: datetime) -> list[VehiclePosition]:
    rows = []
    congestion_map = {0: None, 1: "RUNNING_SMOOTHLY", 2: "STOP_AND_GO",
                      3: "CONGESTION",  4: "SEVERE_CONGESTION"}
    status_map     = {0: "INCOMING_AT", 1: "STOPPED_AT", 2: "IN_TRANSIT_TO"}

    for entity in entities:
        v = entity.get("vehicle")
        if not v:
            continue
        pos  = v.get("position", {}) or {}
        trip = v.get("trip", {})     or {}
        veh  = v.get("vehicle", {})  or {}

        rows.append(VehiclePosition(
            collected_at    = collected_at,
            vehicle_id      = veh.get("id") or entity.get("id", ""),
            trip_id         = trip.get("trip_id") or trip.get("tripId"),
            route_id        = trip.get("route_id") or trip.get("routeId"),
            latitude        = pos.get("latitude"),
            longitude       = pos.get("longitude"),
            bearing         = pos.get("bearing"),
            speed           = pos.get("speed"),
            current_stop_id = v.get("stop_id") or v.get("stopId"),
            current_status  = status_map.get(v.get("current_status") or v.get("currentStatus")),
            congestion      = congestion_map.get(v.get("congestion_level") or v.get("congestionLevel")),
        ))
    return rows


def parse_service_alerts(entities: list, collected_at: datetime) -> list[ServiceAlert]:
    rows = []
    for entity in entities:
        alert = entity.get("alert")
        if not alert:
            continue

        # First informed entity
        ie       = (alert.get("informed_entity") or alert.get("informedEntity") or [{}])[0]
        route_id = ie.get("route_id") or ie.get("routeId")
        stop_id  = ie.get("stop_id")  or ie.get("stopId")

        # Active period
        periods      = alert.get("active_period") or alert.get("activePeriod") or [{}]
        ap           = periods[0] if periods else {}
        active_start = _ts_to_datetime(ap.get("start", 0))
        active_end   = _ts_to_datetime(ap.get("end",   0))

        # Text translations
        def _get_text(field):
            obj = alert.get(field) or {}
            trans = obj.get("translation", [])
            return trans[0].get("text") if trans else None

        header = _get_text("header_text") or _get_text("headerText")
        desc   = _get_text("description_text") or _get_text("descriptionText")

        rows.append(ServiceAlert(
            collected_at     = collected_at,
            alert_id         = entity.get("id", ""),
            route_id         = route_id,
            stop_id          = stop_id,
            effect           = str(alert.get("effect", "UNKNOWN_EFFECT")),
            cause            = str(alert.get("cause",  "UNKNOWN_CAUSE")),
            header_text      = header,
            description_text = desc,
            active_start     = active_start,
            active_end       = active_end,
        ))
    return rows


# ── Main polling loop ─────────────────────────────────────────────────────────

def collect_once(session) -> dict:
    """
    Fetch all three feeds and commit to DB.
    Returns a dict with counts of rows inserted.
    """
    collected_at = datetime.utcnow()
    counts = {}

    # Trip Updates
    try:
        entities = _fetch_feed(FEEDS["trip_updates"])
        rows = parse_trip_updates(entities, collected_at)
        session.add_all(rows)
        counts["trip_updates"] = len(rows)
    except Exception as e:
        logger.warning(f"Trip updates feed failed: {e}")
        counts["trip_updates"] = 0

    # Vehicle Positions
    try:
        entities = _fetch_feed(FEEDS["vehicle_positions"])
        rows = parse_vehicle_positions(entities, collected_at)
        session.add_all(rows)
        counts["vehicle_positions"] = len(rows)
    except Exception as e:
        logger.warning(f"Vehicle positions feed failed: {e}")
        counts["vehicle_positions"] = 0

    # Service Alerts
    try:
        entities = _fetch_feed(FEEDS["service_alerts"])
        rows = parse_service_alerts(entities, collected_at)
        session.add_all(rows)
        counts["service_alerts"] = len(rows)
    except Exception as e:
        logger.warning(f"Service alerts feed failed: {e}")
        counts["service_alerts"] = 0

    session.commit()
    return counts


def run(interval: int = 30, run_once: bool = False):
    engine = init_db()
    session = get_session(engine)

    logger.info(f"AT Delay Prophet pipeline starting (interval={interval}s)")
    logger.info("Press Ctrl+C to stop.")

    polls = 0
    try:
        while True:
            try:
                counts = collect_once(session)
                polls += 1
                logger.info(
                    f"Poll #{polls} @ {datetime.utcnow().strftime('%H:%M:%S')} UTC — "
                    f"TripUpdates: {counts['trip_updates']} rows, "
                    f"Vehicles: {counts['vehicle_positions']} rows, "
                    f"Alerts: {counts['service_alerts']} rows"
                )
            except EnvironmentError as e:
                logger.error(str(e))
                break
            except Exception as e:
                logger.error(f"Unexpected error during poll: {e}")

            if run_once:
                logger.info("--once flag set. Exiting after single poll.")
                break

            time.sleep(interval)

    except KeyboardInterrupt:
        logger.info(f"\nStopped after {polls} polls. Data saved to {os.getenv('DB_PATH', 'data/at_delays.db')}")
    finally:
        session.close()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AT Delay Prophet — GTFS-RT data collector")
    parser.add_argument("--interval", type=int, default=30,
                        help="Polling interval in seconds (default: 30)")
    parser.add_argument("--once", action="store_true",
                        help="Run a single poll then exit (for testing)")
    args = parser.parse_args()

    run(interval=args.interval, run_once=args.once)
