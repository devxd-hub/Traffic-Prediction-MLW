"""Traffic, Weather & Accident Record Models Aligned with Group A Schemas (C6–C7)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.database.base import Base


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class TrafficObservation(Base):
    """Time-series traffic observation supporting sensor-level (nullable road_id) & mapped telemetry."""

    __tablename__ = "traffic_observations"
    __table_args__ = (
        UniqueConstraint("dataset_id", "sensor_id", "observed_at_utc", name="uq_traffic_obs_dataset_sensor_ts"),
        Index("ix_traffic_obs_sensor_ts", "dataset_id", "sensor_id", "observed_at_utc"),
        CheckConstraint("latitude IS NULL OR (latitude >= -90.0 AND latitude <= 90.0)", name="traffic_lat_range"),
        CheckConstraint("longitude IS NULL OR (longitude >= -180.0 AND longitude <= 180.0)", name="traffic_lon_range"),
    )

    observation_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    sensor_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    # Nullable cleanly because 0/532 METR-LA & PEMS-BAY sensors carry mapped road_id
    road_id: Mapped[Optional[str]] = mapped_column(
        String(128),
        ForeignKey("road_segments.road_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    observed_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    traffic_speed_mph: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    measurement_unit: Mapped[str] = mapped_column(String(32), default="mph", nullable=False)
    source_name: Mapped[str] = mapped_column(String(128), default="harmonized_telemetry", nullable=False)
    is_outage_zero: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    latitude: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    longitude: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    srid: Mapped[int] = mapped_column(Integer, default=4326, nullable=False)
    metadata_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    created_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)


class WeatherObservation(Base):
    """External meteorological telemetry schema (empty/unpopulated while live weather feed is UNAVAILABLE)."""

    __tablename__ = "weather_observations"
    __table_args__ = (
        UniqueConstraint("source_provider", "location_name", "observed_at_utc", name="uq_weather_obs_source_loc_ts"),
        CheckConstraint("latitude IS NULL OR (latitude >= -90.0 AND latitude <= 90.0)", name="weather_lat_range"),
        CheckConstraint("longitude IS NULL OR (longitude >= -180.0 AND longitude <= 180.0)", name="weather_lon_range"),
    )

    weather_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    location_name: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    road_id: Mapped[Optional[str]] = mapped_column(
        String(128),
        ForeignKey("road_segments.road_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    observed_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    weather_condition: Mapped[str] = mapped_column(String(64), nullable=False)
    precipitation_mm: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    visibility_m: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    source_provider: Mapped[str] = mapped_column(String(128), nullable=False)
    latitude: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    longitude: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    srid: Mapped[int] = mapped_column(Integer, default=4326, nullable=False)
    metadata_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)


class AccidentRecord(Base):
    """Historical city/state crash records & geocoded incident points (SRID 4326)."""

    __tablename__ = "accident_records"
    __table_args__ = (
        CheckConstraint("latitude IS NULL OR (latitude >= -90.0 AND latitude <= 90.0)", name="accident_lat_range"),
        CheckConstraint("longitude IS NULL OR (longitude >= -180.0 AND longitude <= 180.0)", name="accident_lon_range"),
        Index("ix_accident_coords", "latitude", "longitude"),
    )

    accident_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_record_key: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)
    source_dataset: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    city_or_state: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    report_year: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)
    road_id: Mapped[Optional[str]] = mapped_column(
        String(128),
        ForeignKey("road_segments.road_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    occurred_at_utc: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    accidents_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    fatalities_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    severity_label: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    latitude: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    longitude: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    srid: Mapped[int] = mapped_column(Integer, default=4326, nullable=False)
    attributes_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    created_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)
