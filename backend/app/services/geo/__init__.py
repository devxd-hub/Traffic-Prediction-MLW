"""ROADGUARD Geospatial Query & Road-Association Services (SRID 4326 / WGS84) (C6, C10)."""

from .spatial import (
    GeoMatchResult,
    RoadMatchingPolicy,
    SRID_WGS84,
    SpatialRoadHit,
    associate_observation_to_road,
    find_accidents_in_bbox,
    find_nearby_accidents,
    find_nearby_road_segments,
    find_roads_in_bbox,
    validate_wgs84_bbox,
    validate_wgs84_point,
)

__all__ = [
    "GeoMatchResult",
    "RoadMatchingPolicy",
    "SRID_WGS84",
    "SpatialRoadHit",
    "associate_observation_to_road",
    "find_accidents_in_bbox",
    "find_nearby_accidents",
    "find_nearby_road_segments",
    "find_roads_in_bbox",
    "validate_wgs84_bbox",
    "validate_wgs84_point",
]
