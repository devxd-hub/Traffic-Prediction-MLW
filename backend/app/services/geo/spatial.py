"""Geospatial Queries, Coordinate Validation & Principled Road Matching (C6, C10).

Consistent CRS Contract:
- SRID 4326 (WGS84): latitude in [-90.0, 90.0], longitude in [-180.0, 180.0].
- Matches Group A (`backend/app/ml/traffic/utils/geo.py`) Haversine meters & WKT LineStrings (`LON LAT`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from backend.app.ml.traffic.utils.geo import haversine_distance_m, parse_wkt_linestring_coords
from backend.app.models.road import RoadSegment
from backend.app.models.telemetry import AccidentRecord

SRID_WGS84 = 4326
_METERS_PER_DEG_LAT = 111_320.0


class InvalidCoordinateError(ValueError):
    """Raised when latitude, longitude, radius, or bounding box violates WGS84 rules."""


def validate_wgs84_point(latitude: float, longitude: float) -> Tuple[float, float]:
    """Validate finite decimal WGS84 latitude & longitude without mixing CRS units."""
    if isinstance(latitude, bool) or isinstance(longitude, bool):
        raise InvalidCoordinateError("Latitude and longitude must be numbers, not booleans.")
    lat = float(latitude)
    lon = float(longitude)
    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise InvalidCoordinateError(f"Coordinates must be finite, got lat={latitude!r}, lon={longitude!r}.")
    if not (-90.0 <= lat <= 90.0):
        raise InvalidCoordinateError(f"Invalid WGS84 latitude {lat}; expected [-90.0, 90.0].")
    if not (-180.0 <= lon <= 180.0):
        raise InvalidCoordinateError(f"Invalid WGS84 longitude {lon}; expected [-180.0, 180.0].")
    return lat, lon


def validate_wgs84_bbox(
    min_lat: float, min_lon: float, max_lat: float, max_lon: float
) -> Tuple[float, float, float, float]:
    lat1, lon1 = validate_wgs84_point(min_lat, min_lon)
    lat2, lon2 = validate_wgs84_point(max_lat, max_lon)
    if lat1 > lat2 or lon1 > lon2:
        raise InvalidCoordinateError("Bounding box requires min_lat <= max_lat and min_lon <= max_lon.")
    return lat1, lon1, lat2, lon2


def _deg_window_for_radius(lat: float, radius_m: float) -> Tuple[float, float]:
    d_lat = radius_m / _METERS_PER_DEG_LAT
    cos_lat = max(0.01, abs(math.cos(math.radians(lat))))
    d_lon = radius_m / (_METERS_PER_DEG_LAT * cos_lat)
    return d_lat, d_lon


def _point_to_road_distance_m(lat: float, lon: float, road: RoadSegment) -> float:
    """Compute geodesic distance in meters from (lat, lon) to the nearest segment vertex/edge."""
    coords = parse_wgs84_wkt_or_centroid(road)
    if len(coords) == 1:
        return haversine_distance_m(lat, lon, coords[0][0], coords[0][1])

    best_m = float("inf")
    cos_lat = max(0.01, math.cos(math.radians(lat)))
    for i in range(len(coords) - 1):
        lat_a, lon_a = coords[i]
        lat_b, lon_b = coords[i + 1]
        # Local equirectangular projection in meters around query point for accurate perpendicular snap
        ax, ay = (lon_a - lon) * _METERS_PER_DEG_LAT * cos_lat, (lat_a - lat) * _METERS_PER_DEG_LAT
        bx, by = (lon_b - lon) * _METERS_PER_DEG_LAT * cos_lat, (lat_b - lat) * _METERS_PER_DEG_LAT
        dx, dy = bx - ax, by - ay
        seg_len_sq = dx * dx + dy * dy
        if seg_len_sq <= 1e-12:
            d_m = haversine_distance_m(lat, lon, lat_a, lon_a)
        else:
            t = max(0.0, min(1.0, -(ax * dx + ay * dy) / seg_len_sq))
            proj_lat = lat_a + t * (lat_b - lat_a)
            proj_lon = lon_a + t * (lon_b - lon_a)
            d_m = haversine_distance_m(lat, lon, proj_lat, proj_lon)
        if d_m < best_m:
            best_m = d_m
    return best_m


def parse_wgs84_wkt_or_centroid(road: RoadSegment) -> List[Tuple[float, float]]:
    pts = parse_wkt_linestring_coords(road.geometry_wkt)
    if pts:
        # parse_wkt_linestring_coords returns (lon, lat) per WKT X-Y convention; return (lat, lon)
        return [(float(p[1]), float(p[0])) for p in pts]
    return [(float(road.centroid_lat), float(road.centroid_lon))]


@dataclass(frozen=True)
class RoadMatchingPolicy:
    """Explicit documented rule preventing blind nearest-road association on ambiguous/distant points."""

    max_snap_distance_m: float = 50.0
    min_separation_margin_m: float = 10.0
    require_highway_class_match: bool = False


@dataclass(frozen=True)
class SpatialRoadHit:
    road_id: str
    road_name: Optional[str]
    highway_class: Optional[str]
    region_name: str
    distance_m: float
    centroid_lat: float
    centroid_lon: float
    srid: int = SRID_WGS84

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GeoMatchResult:
    status: str  # ASSOCIATED | AMBIGUOUS_TIE_REJECTED | TOO_FAR_UNMAPPED | NO_ROADS_IN_RANGE
    matched_road_id: Optional[str]
    distance_m: Optional[float]
    reason: str
    candidates: List[SpatialRoadHit]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "matched_road_id": self.matched_road_id,
            "distance_m": self.distance_m,
            "reason": self.reason,
            "candidates": [c.to_dict() for c in self.candidates],
        }


def find_nearby_road_segments(
    db: Session,
    *,
    latitude: float,
    longitude: float,
    radius_m: float = 500.0,
    highway_class: Optional[str] = None,
    limit: int = 10,
) -> List[SpatialRoadHit]:
    """Find WGS84 road segments within radius_m ordered by geodesic distance ascending."""
    if radius_m <= 0.0:
        raise InvalidCoordinateError("radius_m must be > 0.")
    if limit < 1:
        raise InvalidCoordinateError("limit must be >= 1.")
    lat, lon = validate_wgs84_point(latitude, longitude)

    dialect = db.bind.dialect.name if db.bind is not None else "sqlite"
    if dialect == "postgresql":
        # PostGIS GiST-backed geography query (SRID 4326, spheroid meters)
        sql = text(
            """
            SELECT road_id, road_name, highway_class, region_name, centroid_lat, centroid_lon,
                   ST_Distance(geom::geography, ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)::geography) AS dist_m
            FROM road_segments
            WHERE ST_DWithin(geom::geography, ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)::geography, :radius_m)
              AND (:hw IS NULL OR highway_class = :hw)
            ORDER BY dist_m ASC
            LIMIT :lim
            """
        )
        rows = db.execute(sql, {"lat": lat, "lon": lon, "radius_m": radius_m, "hw": highway_class, "lim": limit}).mappings().all()
        return [
            SpatialRoadHit(
                road_id=str(r["road_id"]),
                road_name=r["road_name"],
                highway_class=r["highway_class"],
                region_name=str(r["region_name"]),
                distance_m=round(float(r["dist_m"]), 3),
                centroid_lat=float(r["centroid_lat"]),
                centroid_lon=float(r["centroid_lon"]),
            )
            for r in rows
        ]

    # Indexed BBox pre-filter + exact Haversine/LineString distance for non-PostGIS DBs (SQLite tests)
    d_lat, d_lon = _deg_window_for_radius(lat, radius_m)
    stmt = select(RoadSegment).where(
        RoadSegment.max_lat >= lat - d_lat,
        RoadSegment.min_lat <= lat + d_lat,
        RoadSegment.max_lon >= lon - d_lon,
        RoadSegment.min_lon <= lon + d_lon,
    )
    if highway_class:
        stmt = stmt.where(RoadSegment.highway_class == highway_class)

    hits: List[SpatialRoadHit] = []
    for seg in db.scalars(stmt).all():
        dist_m = _point_to_road_distance_m(lat, lon, seg)
        if dist_m <= radius_m:
            hits.append(
                SpatialRoadHit(
                    road_id=seg.road_id,
                    road_name=seg.road_name,
                    highway_class=seg.highway_class,
                    region_name=seg.region_name,
                    distance_m=round(dist_m, 3),
                    centroid_lat=seg.centroid_lat,
                    centroid_lon=seg.centroid_lon,
                )
            )
    hits.sort(key=lambda h: h.distance_m)
    return hits[:limit]


def find_roads_in_bbox(
    db: Session,
    *,
    min_lat: float,
    min_lon: float,
    max_lat: float,
    max_lon: float,
    highway_class: Optional[str] = None,
    limit: int = 100,
) -> List[SpatialRoadHit]:
    """Retrieve road segments intersecting a validated WGS84 bounding box."""
    lat1, lon1, lat2, lon2 = validate_wgs84_bbox(min_lat, min_lon, max_lat, max_lon)
    stmt = select(RoadSegment).where(
        RoadSegment.max_lat >= lat1,
        RoadSegment.min_lat <= lat2,
        RoadSegment.max_lon >= lon1,
        RoadSegment.min_lon <= lon2,
    )
    if highway_class:
        stmt = stmt.where(RoadSegment.highway_class == highway_class)
    stmt = stmt.limit(limit)

    c_lat = (lat1 + lat2) / 2.0
    c_lon = (lon1 + lon2) / 2.0
    return [
        SpatialRoadHit(
            road_id=seg.road_id,
            road_name=seg.road_name,
            highway_class=seg.highway_class,
            region_name=seg.region_name,
            distance_m=round(_point_to_road_distance_m(c_lat, c_lon, seg), 3),
            centroid_lat=seg.centroid_lat,
            centroid_lon=seg.centroid_lon,
        )
        for seg in db.scalars(stmt).all()
    ]


def associate_observation_to_road(
    db: Session,
    *,
    latitude: float,
    longitude: float,
    policy: RoadMatchingPolicy = RoadMatchingPolicy(),
    expected_highway_class: Optional[str] = None,
) -> GeoMatchResult:
    """Associate a GPS point to a road ONLY when snap threshold & ambiguity margin rules pass."""
    lat, lon = validate_wgs84_point(latitude, longitude)
    search_radius = max(policy.max_snap_distance_m * 3.0, 150.0)
    hw_flt = expected_highway_class if policy.require_highway_class_match else None
    cands = find_nearby_road_segments(
        db,
        latitude=lat,
        longitude=lon,
        radius_m=search_radius,
        highway_class=hw_flt,
        limit=5,
    )
    if not cands:
        return GeoMatchResult(
            status="NO_ROADS_IN_RANGE",
            matched_road_id=None,
            distance_m=None,
            reason=f"No road segments exist within {search_radius:.1f} m.",
            candidates=[],
        )

    best = cands[0]
    if best.distance_m > policy.max_snap_distance_m:
        return GeoMatchResult(
            status="TOO_FAR_UNMAPPED",
            matched_road_id=None,
            distance_m=best.distance_m,
            reason=(
                f"Nearest road '{best.road_id}' is {best.distance_m:.2f} m away, exceeding "
                f"max_snap_distance_m={policy.max_snap_distance_m:.1f} m; point kept unmapped."
            ),
            candidates=cands,
        )

    if len(cands) >= 2:
        gap = cands[1].distance_m - best.distance_m
        if gap < policy.min_separation_margin_m:
            return GeoMatchResult(
                status="AMBIGUOUS_TIE_REJECTED",
                matched_road_id=None,
                distance_m=best.distance_m,
                reason=(
                    f"Ambiguous intersection tie: '{best.road_id}' ({best.distance_m:.2f} m) vs "
                    f"'{cands[1].road_id}' ({cands[1].distance_m:.2f} m), separation {gap:.2f} m < "
                    f"min_separation_margin_m={policy.min_separation_margin_m:.1f} m."
                ),
                candidates=cands,
            )

    return GeoMatchResult(
        status="ASSOCIATED",
        matched_road_id=best.road_id,
        distance_m=best.distance_m,
        reason=f"Snapped to '{best.road_id}' at {best.distance_m:.2f} m within strict policy bounds.",
        candidates=cands,
    )


def find_nearby_accidents(
    db: Session,
    *,
    latitude: float,
    longitude: float,
    radius_m: float = 1000.0,
    min_year: Optional[int] = None,
    limit: int = 20,
) -> List[Dict[str, Any]]:
    """Retrieve geocoded accident records within radius_m sorted by WGS84 geodesic distance."""
    if radius_m <= 0.0:
        raise InvalidCoordinateError("radius_m must be > 0.")
    lat, lon = validate_wgs84_point(latitude, longitude)
    d_lat, d_lon = _deg_window_for_radius(lat, radius_m)

    stmt = select(AccidentRecord).where(
        AccidentRecord.latitude.is_not(None),
        AccidentRecord.longitude.is_not(None),
        AccidentRecord.latitude >= lat - d_lat,
        AccidentRecord.latitude <= lat + d_lat,
        AccidentRecord.longitude >= lon - d_lon,
        AccidentRecord.longitude <= lon + d_lon,
    )
    if min_year is not None:
        stmt = stmt.where(AccidentRecord.report_year >= int(min_year))

    results: List[Dict[str, Any]] = []
    for rec in db.scalars(stmt).all():
        d_m = haversine_distance_m(lat, lon, float(rec.latitude), float(rec.longitude))
        if d_m <= radius_m:
            results.append({
                "accident_id": rec.accident_id,
                "source_record_key": rec.source_record_key,
                "source_dataset": rec.source_dataset,
                "city_or_state": rec.city_or_state,
                "report_year": rec.report_year,
                "road_id": rec.road_id,
                "severity_label": rec.severity_label,
                "accidents_count": rec.accidents_count,
                "fatalities_count": rec.fatalities_count,
                "coordinate_granularity": (rec.attributes_json or {}).get("coordinate_granularity"),
                "latitude": rec.latitude,
                "longitude": rec.longitude,
                "distance_m": round(d_m, 3),
                "srid": SRID_WGS84,
            })
    results.sort(key=lambda x: x["distance_m"])
    return results[:limit]


def find_accidents_in_bbox(
    db: Session,
    *,
    min_lat: float,
    min_lon: float,
    max_lat: float,
    max_lon: float,
    min_year: Optional[int] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """Retrieve geocoded accident records intersecting a validated WGS84 bounding box."""
    lat1, lon1, lat2, lon2 = validate_wgs84_bbox(min_lat, min_lon, max_lat, max_lon)
    stmt = select(AccidentRecord).where(
        AccidentRecord.latitude.is_not(None),
        AccidentRecord.longitude.is_not(None),
        AccidentRecord.latitude >= lat1,
        AccidentRecord.latitude <= lat2,
        AccidentRecord.longitude >= lon1,
        AccidentRecord.longitude <= lon2,
    )
    if min_year is not None:
        stmt = stmt.where(AccidentRecord.report_year >= int(min_year))
    stmt = stmt.limit(max(1, int(limit)))
    c_lat = (lat1 + lat2) / 2.0
    c_lon = (lon1 + lon2) / 2.0
    results: List[Dict[str, Any]] = []
    for rec in db.scalars(stmt).all():
        d_m = haversine_distance_m(c_lat, c_lon, float(rec.latitude), float(rec.longitude))
        results.append({
            "accident_id": rec.accident_id,
            "source_record_key": rec.source_record_key,
            "source_dataset": rec.source_dataset,
            "city_or_state": rec.city_or_state,
            "report_year": rec.report_year,
            "road_id": rec.road_id,
            "severity_label": rec.severity_label,
            "accidents_count": rec.accidents_count,
            "fatalities_count": rec.fatalities_count,
            "coordinate_granularity": (rec.attributes_json or {}).get("coordinate_granularity"),
            "latitude": rec.latitude,
            "longitude": rec.longitude,
            "distance_m": round(d_m, 3),
            "srid": SRID_WGS84,
        })
    results.sort(key=lambda x: x["distance_m"])
    return results[:limit]
