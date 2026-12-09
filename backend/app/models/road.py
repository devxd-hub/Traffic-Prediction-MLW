"""Road Network & Topology Persistence Models Preserving Stable Group A Identifiers (C6–C7)."""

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
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database.base import Base


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class RoadSegment(Base):
    """Canonical road segment with consistent WGS84 (SRID 4326) coordinates and WKT geometry."""

    __tablename__ = "road_segments"
    __table_args__ = (
        CheckConstraint("srid = 4326", name="road_segments_srid_4326"),
        CheckConstraint("centroid_lat >= -90.0 AND centroid_lat <= 90.0", name="road_segments_lat_range"),
        CheckConstraint("centroid_lon >= -180.0 AND centroid_lon <= 180.0", name="road_segments_lon_range"),
        Index("ix_road_segments_bbox", "min_lat", "max_lat", "min_lon", "max_lon"),
        Index("ix_road_segments_centroid", "centroid_lat", "centroid_lon"),
    )

    road_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    region_name: Mapped[str] = mapped_column(String(128), index=True)
    road_name: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    highway_class: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    speed_limit_kph: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    lanes: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    length_m: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    # Consistent SRID 4326 (WGS84): longitude/latitude decimal degrees + LineString WKT
    srid: Mapped[int] = mapped_column(Integer, default=4326, nullable=False)
    geometry_wkt: Mapped[str] = mapped_column(Text, nullable=False)
    centroid_lat: Mapped[float] = mapped_column(Float, nullable=False)
    centroid_lon: Mapped[float] = mapped_column(Float, nullable=False)
    min_lat: Mapped[float] = mapped_column(Float, nullable=False)
    min_lon: Mapped[float] = mapped_column(Float, nullable=False)
    max_lat: Mapped[float] = mapped_column(Float, nullable=False)
    max_lon: Mapped[float] = mapped_column(Float, nullable=False)
    created_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)

    outgoing_connections = relationship(
        "RoadConnection",
        foreign_keys="RoadConnection.source_road_id",
        back_populates="source_road",
        cascade="all, delete-orphan",
    )


class RoadConnection(Base):
    """Directed edge connecting downstream traffic road segments (matches A15 adjacency semantics)."""

    __tablename__ = "road_connections"
    __table_args__ = (
        UniqueConstraint("source_road_id", "target_road_id", name="uq_road_connections_edge"),
        CheckConstraint("source_road_id <> target_road_id", name="ck_no_self_loop_connection"),
    )

    connection_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_road_id: Mapped[str] = mapped_column(
        String(128),
        ForeignKey("road_segments.road_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    target_road_id: Mapped[str] = mapped_column(
        String(128),
        ForeignKey("road_segments.road_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    distance_m: Mapped[float] = mapped_column(Float, nullable=False)
    adjacency_weight: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    connection_type: Mapped[str] = mapped_column(String(64), default="directed_flow", nullable=False)

    source_road = relationship(
        "RoadSegment",
        foreign_keys=[source_road_id],
        back_populates="outgoing_connections",
    )
    target_road = relationship("RoadSegment", foreign_keys=[target_road_id])
