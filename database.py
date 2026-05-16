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
