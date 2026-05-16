"""
database.py — AT Delay Prophet
Schema definition and storage layer using SQLite + SQLAlchemy.
All collected trip updates and vehicle positions land here.
"""

from sqlalchemy import (
    create_engine, Column, Integer, String, Float, DateTime, Boolean, Index
)
from sqlalchemy.orm import DeclarativeBase, Session
from datetime import datetime
from loguru import logger
import os


DB_PATH = os.getenv("DB_PATH", "data/at_delays.db")


class Base(DeclarativeBase):
    pass


class TripUpdate(Base):
    """
    One row per stop-time update from the GTFS-RT TripUpdates feed.
    Each row captures how late a specific trip is at a specific stop.
    """
    __tablename__ = "trip_updates"

    id                  = Column(Integer, primary_key=True, autoincrement=True)
    collected_at        = Column(DateTime, nullable=False)          # when we polled the API
    trip_id             = Column(String, nullable=False)
    route_id            = Column(String, nullable=False)
    direction_id        = Column(Integer)
    stop_id             = Column(String, nullable=False)
    stop_sequence       = Column(Integer)
    arrival_delay       = Column(Integer)   # seconds; negative = early
    departure_delay     = Column(Integer)   # seconds
    scheduled_arrival   = Column(DateTime)
    scheduled_departure = Column(DateTime)
    vehicle_id          = Column(String)
    start_date          = Column(String)    # YYYYMMDD service date

    __table_args__ = (
        Index("ix_trip_route_time", "route_id", "collected_at"),
        Index("ix_trip_id", "trip_id"),
    )


class VehiclePosition(Base):
    """
    One row per vehicle position snapshot.
    Used for speed / congestion feature engineering.
    """
    __tablename__ = "vehicle_positions"

    id              = Column(Integer, primary_key=True, autoincrement=True)
    collected_at    = Column(DateTime, nullable=False)
    vehicle_id      = Column(String, nullable=False)
    trip_id         = Column(String)
    route_id        = Column(String)
    latitude        = Column(Float)
    longitude       = Column(Float)
    bearing         = Column(Float)         # degrees
    speed           = Column(Float)         # m/s
    current_stop_id = Column(String)
    current_status  = Column(String)        # STOPPED_AT / IN_TRANSIT_TO / INCOMING_AT
    congestion      = Column(String)        # RUNNING_SMOOTHLY / STOP_AND_GO / CONGESTION

    __table_args__ = (
        Index("ix_vp_vehicle_time", "vehicle_id", "collected_at"),
        Index("ix_vp_route_time",   "route_id",   "collected_at"),
    )


class ServiceAlert(Base):
    """
    Active service alerts (disruptions, detours, cancellations).
    """
    __tablename__ = "service_alerts"

    id              = Column(Integer, primary_key=True, autoincrement=True)
    collected_at    = Column(DateTime, nullable=False)
    alert_id        = Column(String, nullable=False)
    route_id        = Column(String)
    stop_id         = Column(String)
    effect          = Column(String)        # SIGNIFICANT_DELAYS / DETOUR / NO_SERVICE etc.
    cause           = Column(String)
    header_text     = Column(String)
    description_text= Column(String)
    active_start    = Column(DateTime)
    active_end      = Column(DateTime)

    __table_args__ = (
        Index("ix_alert_route", "route_id", "collected_at"),
    )


def get_engine(db_path: str = DB_PATH):
    os.makedirs(os.path.dirname(db_path) if os.path.dirname(db_path) else ".", exist_ok=True)
    engine = create_engine(f"sqlite:///{db_path}", echo=False)
    return engine


def init_db(engine=None):
    """Create all tables if they don't exist."""
    if engine is None:
        engine = get_engine()
    Base.metadata.create_all(engine)
    logger.info(f"Database initialised at {DB_PATH}")
    return engine


def get_session(engine=None):
    if engine is None:
        engine = get_engine()
    return Session(engine)
