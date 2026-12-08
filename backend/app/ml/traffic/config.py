"""Centralized configuration for ROADGUARD A.4 road-network and graph preparation."""

from dataclasses import dataclass, field, replace
import json
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple

ExtractionMode = Literal["bbox", "place", "polygon"]
AdjacencyMode = Literal["topological", "distance", "hybrid"]

VALID_EXTRACTION_MODES = ("bbox", "place", "polygon")
VALID_NETWORK_TYPES = ("drive", "drive_service", "walk", "bike", "all", "all_private")
VALID_ADJACENCY_MODES = ("topological", "distance", "hybrid")

PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CACHE_DIR = PROJECT_ROOT / "datasets" / "cache" / "road_network"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "datasets" / "processed" / "road_network"

DEFAULT_INCLUDED_ROAD_TYPES: Tuple[str, ...] = (
    "motorway",
    "motorway_link",
    "trunk",
    "trunk_link",
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
    "tertiary",
    "tertiary_link",
    "residential",
    "unclassified",
    "service",
)

DEFAULT_EXCLUDED_ROAD_TYPES: Tuple[str, ...] = (
    "footway",
    "cycleway",
    "pedestrian",
    "path",
    "steps",
    "bridleway",
    "corridor",
    "track",
)


@dataclass(frozen=True)
class GeoBounds:
    """WGS84 (EPSG:4326) bounding box for regional road-network extraction."""

    min_lat: float
    max_lat: float
    min_lon: float
    max_lon: float

    def __post_init__(self) -> None:
        if not (-90.0 <= self.min_lat < self.max_lat <= 90.0):
            raise ValueError(
                f"Invalid latitude bounds [{self.min_lat}, {self.max_lat}]: "
                "must satisfy -90.0 <= min_lat < max_lat <= 90.0."
            )
        if not (-180.0 <= self.min_lon < self.max_lon <= 180.0):
            raise ValueError(
                f"Invalid longitude bounds [{self.min_lon}, {self.max_lon}]: "
                "must satisfy -180.0 <= min_lon < max_lon <= 180.0."
            )

    def as_tuple(self) -> Tuple[float, float, float, float]:
        """Return bounds as (min_lat, max_lat, min_lon, max_lon)."""
        return (self.min_lat, self.max_lat, self.min_lon, self.max_lon)

    def as_osmnx_bbox(self) -> Tuple[float, float, float, float]:
        """Return bounds in (left, bottom, right, top) = (min_lon, min_lat, max_lon, max_lat) order."""
        return (self.min_lon, self.min_lat, self.max_lon, self.max_lat)


@dataclass(frozen=True)
class AdjacencyConfig:
    """Configuration for road-network adjacency construction (A15)."""

    mode: AdjacencyMode = "topological"
    directed: bool = True
    include_self_loops: bool = False
    distance_threshold_m: float = 5000.0
    sigma_m: float = 1000.0
    min_weight: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in VALID_ADJACENCY_MODES:
            raise ValueError(
                f"Invalid adjacency mode '{self.mode}'. Expected one of {VALID_ADJACENCY_MODES}."
            )
        if self.distance_threshold_m <= 0.0:
            raise ValueError("distance_threshold_m must be > 0.")
        if self.sigma_m <= 0.0:
            raise ValueError("sigma_m must be > 0.")
        if self.min_weight < 0.0:
            raise ValueError("min_weight must be >= 0.")


@dataclass(frozen=True)
class SensorMappingConfig:
    """Configuration for mapping traffic sensors onto road segments (A15)."""

    max_snap_distance_m: float = 250.0
    prefer_same_direction: bool = True
    allow_unmatched_sensors: bool = True
    sensor_id_column: str = "sensor_id"

    def __post_init__(self) -> None:
        if self.max_snap_distance_m <= 0.0:
            raise ValueError("max_snap_distance_m must be > 0.")
        if not self.sensor_id_column or not self.sensor_id_column.strip():
            raise ValueError("sensor_id_column must be a non-empty string.")


@dataclass(frozen=True)
class TrafficGraphConfig:
    """Top-level configuration for ROADGUARD A.4 road-network graph preparation."""

    region_name: str
    extraction_mode: ExtractionMode = "place"
    bounds: Optional[GeoBounds] = None
    place_query: Optional[str] = None
    polygon_wkt: Optional[str] = None
    network_type: str = "drive"
    included_road_types: Tuple[str, ...] = DEFAULT_INCLUDED_ROAD_TYPES
    excluded_road_types: Tuple[str, ...] = DEFAULT_EXCLUDED_ROAD_TYPES
    crs: str = "EPSG:4326"
    projected_crs: str = "EPSG:3857"
    snapping_tolerance_m: float = 15.0
    cache_dir: Path = DEFAULT_CACHE_DIR
    output_dir: Path = DEFAULT_OUTPUT_DIR
    adjacency: AdjacencyConfig = field(default_factory=AdjacencyConfig)
    sensor_mapping: SensorMappingConfig = field(default_factory=SensorMappingConfig)

    def __post_init__(self) -> None:
        if not self.region_name or not self.region_name.strip():
            raise ValueError("region_name must be a non-empty string.")

        if self.extraction_mode not in VALID_EXTRACTION_MODES:
            raise ValueError(
                f"Invalid extraction_mode '{self.extraction_mode}'. "
                f"Expected one of {VALID_EXTRACTION_MODES}."
            )

        if self.extraction_mode == "bbox" and self.bounds is None:
            raise ValueError("bounds must be provided when extraction_mode is 'bbox'.")
        if self.extraction_mode == "place" and (not self.place_query or not self.place_query.strip()):
            raise ValueError("place_query must be provided when extraction_mode is 'place'.")
        if self.extraction_mode == "polygon" and (not self.polygon_wkt or not self.polygon_wkt.strip()):
            raise ValueError("polygon_wkt must be provided when extraction_mode is 'polygon'.")

        if self.network_type not in VALID_NETWORK_TYPES:
            raise ValueError(
                f"Invalid network_type '{self.network_type}'. "
                f"Expected one of {VALID_NETWORK_TYPES}."
            )

        if not self.included_road_types:
            raise ValueError("included_road_types must contain at least one road type.")

        overlap = set(self.included_road_types).intersection(self.excluded_road_types)
        if overlap:
            raise ValueError(
                f"Road types cannot appear in both included and excluded lists: {sorted(overlap)}"
            )

        if not self.crs or not self.crs.strip():
            raise ValueError("crs must be a non-empty CRS string.")
        if not self.projected_crs or not self.projected_crs.strip():
            raise ValueError("projected_crs must be a non-empty CRS string.")
        if self.snapping_tolerance_m < 0.0:
            raise ValueError("snapping_tolerance_m must be >= 0.")

        object.__setattr__(self, "cache_dir", Path(self.cache_dir))
        object.__setattr__(self, "output_dir", Path(self.output_dir))

    def region_output_dir(self) -> Path:
        """Return region-specific output directory under output_dir."""
        slug = self.region_name.strip().lower().replace(" ", "_")
        return self.output_dir / slug


def _parse_config_dict(raw: Dict[str, Any]) -> TrafficGraphConfig:
    """Build and validate a TrafficGraphConfig from a plain dictionary."""
    data = dict(raw)

    if "bounds" in data and isinstance(data["bounds"], dict):
        data["bounds"] = GeoBounds(**data["bounds"])
    if "adjacency" in data and isinstance(data["adjacency"], dict):
        data["adjacency"] = AdjacencyConfig(**data["adjacency"])
    if "sensor_mapping" in data and isinstance(data["sensor_mapping"], dict):
        data["sensor_mapping"] = SensorMappingConfig(**data["sensor_mapping"])

    if "included_road_types" in data and isinstance(data["included_road_types"], list):
        data["included_road_types"] = tuple(data["included_road_types"])
    if "excluded_road_types" in data and isinstance(data["excluded_road_types"], list):
        data["excluded_road_types"] = tuple(data["excluded_road_types"])

    return TrafficGraphConfig(**data)


def load_traffic_graph_config(
    config_path: Optional[Path] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> TrafficGraphConfig:
    """Load TrafficGraphConfig from JSON file and/or keyword overrides.

    Either `config_path` or `overrides` (with at least `region_name` and extraction source)
    must be supplied.
    """
    merged: Dict[str, Any] = {}

    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        with open(path, "r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected JSON object in config file: {path}")
        merged.update(loaded)

    if overrides:
        merged.update(overrides)

    if not merged:
        raise ValueError("Cannot load TrafficGraphConfig: provide config_path or overrides.")

    return _parse_config_dict(merged)


def with_region_paths(
    config: TrafficGraphConfig,
    cache_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> TrafficGraphConfig:
    """Return a copy of config with updated cache_dir and/or output_dir."""
    updates: Dict[str, Any] = {}
    if cache_dir is not None:
        updates["cache_dir"] = Path(cache_dir)
    if output_dir is not None:
        updates["output_dir"] = Path(output_dir)
    return replace(config, **updates)
