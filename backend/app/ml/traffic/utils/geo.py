"""Geospatial utility functions for ROADGUARD A.4 road-network processing."""

import math
import re
from typing import Any, List, Optional, Sequence, Tuple

from ..config import GeoBounds

EARTH_RADIUS_M = 6_371_008.8
_WKT_LINESTRING_RE = re.compile(r"^\s*LINESTRING\s*\((.+)\)\s*$", re.IGNORECASE)


def is_valid_wgs84(lat: float, lon: float) -> bool:
    """Return True if (lat, lon) are finite WGS84 coordinates."""
    return (
        math.isfinite(lat)
        and math.isfinite(lon)
        and -90.0 <= lat <= 90.0
        and -180.0 <= lon <= 180.0
    )


def point_in_bounds(lat: float, lon: float, bounds: GeoBounds) -> bool:
    """Return True if a WGS84 coordinate point falls within GeoBounds."""
    if not is_valid_wgs84(lat, lon):
        return False
    return (
        bounds.min_lat <= lat <= bounds.max_lat
        and bounds.min_lon <= lon <= bounds.max_lon
    )


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in meters between two WGS84 points."""
    if not (is_valid_wgs84(lat1, lon1) and is_valid_wgs84(lat2, lon2)):
        raise ValueError("Coordinates must be valid WGS84 values.")

    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return EARTH_RADIUS_M * c


def build_linestring_wkt(coords_lon_lat: Sequence[Tuple[float, float]]) -> str:
    """Format a sequence of (lon, lat) pairs as a WKT LINESTRING without requiring Shapely."""
    if len(coords_lon_lat) < 2:
        raise ValueError("A LineString requires at least 2 (lon, lat) coordinate pairs.")
    for lon, lat in coords_lon_lat:
        if not is_valid_wgs84(lat, lon):
            raise ValueError(f"Invalid (lon, lat) point in LineString: ({lon}, {lat}).")
    formatted = ", ".join(f"{lon} {lat}" for lon, lat in coords_lon_lat)
    return f"LINESTRING ({formatted})"


def parse_wkt_linestring_coords(wkt: str) -> List[Tuple[float, float]]:
    """Parse a WKT LINESTRING into a list of (lon, lat) float tuples."""
    if not wkt or not isinstance(wkt, str):
        raise ValueError("WKT string must be non-empty.")
    match = _WKT_LINESTRING_RE.match(wkt)
    if not match:
        raise ValueError(f"Unsupported or invalid WKT LineString: {wkt!r}")
    coords: List[Tuple[float, float]] = []
    for pair in match.group(1).split(","):
        parts = pair.strip().split()
        if len(parts) < 2:
            raise ValueError(f"Malformed coordinate pair in WKT: {pair!r}")
        lon = float(parts[0])
        lat = float(parts[1])
        coords.append((lon, lat))
    if len(coords) < 2:
        raise ValueError("Parsed WKT LineString must contain at least 2 points.")
    return coords


def linestring_length_m(coords_lon_lat: Sequence[Tuple[float, float]]) -> float:
    """Compute geodesic path length in meters along a sequence of (lon, lat) points."""
    if len(coords_lon_lat) < 2:
        return 0.0
    total = 0.0
    for (lon1, lat1), (lon2, lat2) in zip(coords_lon_lat[:-1], coords_lon_lat[1:]):
        total += haversine_distance_m(lat1, lon1, lat2, lon2)
    return total


def geometry_to_wkt(geom: Any) -> Optional[str]:
    """Convert a Shapely geometry or WKT string into a normalized WKT string."""
    if geom is None:
        return None
    if isinstance(geom, str):
        stripped = geom.strip()
        return stripped or None
    if hasattr(geom, "wkt"):
        return str(geom.wkt)
    raise TypeError(f"Unsupported geometry object of type {type(geom).__name__}.")


def require_shapely() -> Any:
    """Lazily import shapely.geometry, raising a clear error if not installed."""
    try:
        from shapely import geometry  # type: ignore import-not-found
        return geometry
    except ImportError as exc:
        raise ImportError(
            "Shapely is required for geometric operations. Install project dependencies from pyproject.toml."
        ) from exc
