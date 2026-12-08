"""Data contracts and schemas for ROADGUARD A.4 road-network graph preparation.

Identity Separation Contract:
- `osm_node_id`: Raw OpenStreetMap node identifier (integer).
- `osm_way_id`: Raw OpenStreetMap way identifier (integer or tuple of integers if simplified).
- `edge_id`: Deterministic internal graph edge identifier (`edge:<u_node_id>:<v_node_id>:<key>`).
- `canonical_segment_idx`: Dense 0-based canonical integer index (`0..E-1`) for ML tensors/matrices.
- `sensor_id`: External traffic sensor identifier (string, e.g., `"773869"` or `"400001"`).

These five identifiers must never be treated as interchangeable.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

ValidationSeverity = Literal["BLOCKING", "WARNING", "INFO"]
RelationshipType = Literal["topological", "distance", "hybrid"]

VALID_SEVERITIES = ("BLOCKING", "WARNING", "INFO")
VALID_RELATIONSHIP_TYPES = ("topological", "distance", "hybrid")


def _validate_wgs84_pair(lat: float, lon: float) -> None:
    if not (math.isfinite(lat) and -90.0 <= lat <= 90.0):
        raise ValueError(f"Invalid WGS84 latitude: {lat}. Expected [-90.0, 90.0].")
    if not (math.isfinite(lon) and -180.0 <= lon <= 180.0):
        raise ValueError(f"Invalid WGS84 longitude: {lon}. Expected [-180.0, 180.0].")


@dataclass(frozen=True)
class RoadNodeRecord:
    """Graph node representing an intersection or road-segment endpoint."""

    node_id: str
    lat: float
    lon: float
    osm_node_id: Optional[int] = None
    is_intersection: bool = False
    street_count: Optional[int] = None
    in_degree: int = 0
    out_degree: int = 0

    def __post_init__(self) -> None:
        if not self.node_id or not self.node_id.strip():
            raise ValueError("node_id must be a non-empty string.")
        if self.osm_node_id is not None and (
            isinstance(self.osm_node_id, bool) or not isinstance(self.osm_node_id, int) or self.osm_node_id <= 0
        ):
            raise ValueError(f"osm_node_id must be a positive integer, got {self.osm_node_id!r}.")
        _validate_wgs84_pair(self.lat, self.lon)
        if self.street_count is not None and self.street_count < 0:
            raise ValueError(f"street_count must be >= 0, got {self.street_count}.")
        if self.in_degree < 0 or self.out_degree < 0:
            raise ValueError("in_degree and out_degree must be >= 0.")


@dataclass(frozen=True)
class RoadEdgeRecord:
    """Directed graph edge representing a single road segment between two nodes.

    Unavailable source attributes must remain `None` rather than being fabricated.
    """

    edge_id: str
    u_node_id: str
    v_node_id: str
    key: int = 0
    canonical_segment_idx: Optional[int] = None
    osm_way_id: Optional[Union[int, Tuple[int, ...]]] = None
    highway: Optional[str] = None
    length_m: Optional[float] = None
    oneway: Optional[bool] = None
    maxspeed_kph: Optional[float] = None
    lanes: Optional[int] = None
    name: Optional[str] = None
    geometry_wkt: Optional[str] = None
    bridge: Optional[str] = None
    tunnel: Optional[str] = None
    access: Optional[str] = None
    junction: Optional[str] = None
    source: str = "openstreetmap"

    @property
    def road_id(self) -> str:
        """Canonical road segment identifier (alias for edge_id)."""
        return self.edge_id

    @property
    def source_way_id(self) -> Optional[Union[int, Tuple[int, ...]]]:
        """Original OSM way identifier(s)."""
        return self.osm_way_id

    @property
    def start_node(self) -> str:
        """Start node_id of the directed segment."""
        return self.u_node_id

    @property
    def end_node(self) -> str:
        """End node_id of the directed segment."""
        return self.v_node_id

    def __post_init__(self) -> None:
        if not self.edge_id or not self.edge_id.strip():
            raise ValueError("edge_id must be a non-empty string.")
        if not self.u_node_id or not self.u_node_id.strip():
            raise ValueError("u_node_id must be a non-empty string.")
        if not self.v_node_id or not self.v_node_id.strip():
            raise ValueError("v_node_id must be a non-empty string.")
        if isinstance(self.key, bool) or not isinstance(self.key, int) or self.key < 0:
            raise ValueError(f"key must be a non-negative integer, got {self.key!r}.")
        if self.canonical_segment_idx is not None and (
            isinstance(self.canonical_segment_idx, bool)
            or not isinstance(self.canonical_segment_idx, int)
            or self.canonical_segment_idx < 0
        ):
            raise ValueError(
                f"canonical_segment_idx must be a non-negative integer, got {self.canonical_segment_idx!r}."
            )
        if self.osm_way_id is not None:
            if isinstance(self.osm_way_id, tuple):
                if not self.osm_way_id or any(
                    isinstance(w, bool) or not isinstance(w, int) or w <= 0 for w in self.osm_way_id
                ):
                    raise ValueError(f"osm_way_id tuple must contain positive integers, got {self.osm_way_id!r}.")
            elif isinstance(self.osm_way_id, bool) or not isinstance(self.osm_way_id, int) or self.osm_way_id <= 0:
                raise ValueError(f"osm_way_id must be a positive integer, got {self.osm_way_id!r}.")
        if self.length_m is not None and (not math.isfinite(self.length_m) or self.length_m < 0.0):
            raise ValueError(f"length_m must be a finite non-negative float, got {self.length_m!r}.")
        if self.maxspeed_kph is not None and (not math.isfinite(self.maxspeed_kph) or self.maxspeed_kph <= 0.0):
            raise ValueError(f"maxspeed_kph must be > 0 when present, got {self.maxspeed_kph!r}.")
        if self.lanes is not None and (isinstance(self.lanes, bool) or not isinstance(self.lanes, int) or self.lanes <= 0):
            raise ValueError(f"lanes must be a positive integer when present, got {self.lanes!r}.")


@dataclass(frozen=True)
class IntersectionRecord:
    """Structured intersection entity linking incoming and outgoing road segments."""

    intersection_id: str
    node_id: str
    lat: float
    lon: float
    osm_node_id: Optional[int] = None
    incoming_edge_ids: Tuple[str, ...] = ()
    outgoing_edge_ids: Tuple[str, ...] = ()
    street_count: Optional[int] = None
    is_complex: bool = False
    is_ambiguous: bool = False
    ambiguity_note: Optional[str] = None

    @property
    def connected_road_ids(self) -> Tuple[str, ...]:
        """Sorted unique road/edge IDs connected to this intersection."""
        return tuple(sorted(set(self.incoming_edge_ids).union(self.outgoing_edge_ids)))

    @property
    def connected_segment_count(self) -> int:
        """Total number of unique directed road segments incident to this intersection."""
        return len(self.connected_road_ids)

    def __post_init__(self) -> None:
        if not self.intersection_id or not self.intersection_id.strip():
            raise ValueError("intersection_id must be a non-empty string.")
        if not self.node_id or not self.node_id.strip():
            raise ValueError("node_id must be a non-empty string.")
        _validate_wgs84_pair(self.lat, self.lon)
        if self.osm_node_id is not None and (
            isinstance(self.osm_node_id, bool) or not isinstance(self.osm_node_id, int) or self.osm_node_id <= 0
        ):
            raise ValueError(f"osm_node_id must be a positive integer, got {self.osm_node_id!r}.")


@dataclass(frozen=True)
class GraphMetadata:
    """High-level metadata describing a constructed ROADGUARD road-network graph."""

    region_name: str
    graph_type: str = "networkx.MultiDiGraph"
    crs: str = "EPSG:4326"
    network_type: str = "drive"
    included_road_types: Tuple[str, ...] = ()
    excluded_road_types: Tuple[str, ...] = ()
    node_count: int = 0
    edge_count: int = 0
    intersection_count: int = 0
    road_segment_count: int = 0
    directed: bool = True
    bounds: Optional[Tuple[float, float, float, float]] = None
    source: str = "openstreetmap"
    created_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self) -> None:
        if not self.region_name or not self.region_name.strip():
            raise ValueError("region_name must be a non-empty string.")
        if (
            self.node_count < 0
            or self.edge_count < 0
            or self.intersection_count < 0
            or self.road_segment_count < 0
        ):
            raise ValueError("Graph entity counts must be non-negative.")


@dataclass(frozen=True)
class AdjacencyRecord:
    """Single directed or undirected adjacency entry between two canonical road segments."""

    source_idx: int
    target_idx: int
    source_edge_id: str
    target_edge_id: str
    weight: float
    relationship_type: RelationshipType = "topological"
    directed: bool = True

    def __post_init__(self) -> None:
        if self.source_idx < 0 or self.target_idx < 0:
            raise ValueError("source_idx and target_idx must be >= 0.")
        if not self.source_edge_id or not self.target_edge_id:
            raise ValueError("source_edge_id and target_edge_id must be non-empty strings.")
        if not math.isfinite(self.weight) or self.weight < 0.0:
            raise ValueError(f"weight must be finite and >= 0, got {self.weight!r}.")
        if self.relationship_type not in VALID_RELATIONSHIP_TYPES:
            raise ValueError(
                f"Invalid relationship_type '{self.relationship_type}'. "
                f"Expected one of {VALID_RELATIONSHIP_TYPES}."
            )


@dataclass(frozen=True)
class SensorMappingRecord:
    """Mapping from an external traffic sensor ID to a canonical road segment."""

    sensor_id: str
    edge_id: Optional[str] = None
    canonical_segment_idx: Optional[int] = None
    snap_distance_m: Optional[float] = None
    sensor_lat: Optional[float] = None
    sensor_lon: Optional[float] = None
    matched: bool = False
    match_note: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.sensor_id or not self.sensor_id.strip():
            raise ValueError("sensor_id must be a non-empty string.")
        if self.matched:
            if not self.edge_id or not self.edge_id.strip():
                raise ValueError("Matched SensorMappingRecord requires a non-empty edge_id.")
            if self.canonical_segment_idx is None or self.canonical_segment_idx < 0:
                raise ValueError("Matched SensorMappingRecord requires canonical_segment_idx >= 0.")
        if self.snap_distance_m is not None and (
            not math.isfinite(self.snap_distance_m) or self.snap_distance_m < 0.0
        ):
            raise ValueError(f"snap_distance_m must be finite and >= 0, got {self.snap_distance_m!r}.")
        if self.sensor_lat is not None and self.sensor_lon is not None:
            _validate_wgs84_pair(self.sensor_lat, self.sensor_lon)


@dataclass(frozen=True)
class ValidationIssue:
    """Single validation finding emitted during A16 graph validation."""

    rule_id: str
    category: str
    severity: ValidationSeverity
    message: str
    entity_id: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.rule_id or not self.rule_id.strip():
            raise ValueError("rule_id must be a non-empty string.")
        if not self.category or not self.category.strip():
            raise ValueError("category must be a non-empty string.")
        if self.severity not in VALID_SEVERITIES:
            raise ValueError(f"Invalid severity '{self.severity}'. Expected one of {VALID_SEVERITIES}.")
        if not self.message or not self.message.strip():
            raise ValueError("message must be a non-empty string.")


@dataclass
class ValidationResult:
    """Aggregated validation outcome for A16 graph data validation."""

    passed: bool
    blocking_count: int = 0
    warning_count: int = 0
    info_count: int = 0
    issues: List[ValidationIssue] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_issues(
        cls,
        issues: List[ValidationIssue],
        summary: Optional[Dict[str, Any]] = None,
    ) -> "ValidationResult":
        """Construct a ValidationResult and compute severity counts from issues."""
        blocking = sum(1 for item in issues if item.severity == "BLOCKING")
        warning = sum(1 for item in issues if item.severity == "WARNING")
        info = sum(1 for item in issues if item.severity == "INFO")
        return cls(
            passed=(blocking == 0),
            blocking_count=blocking,
            warning_count=warning,
            info_count=info,
            issues=list(issues),
            summary=dict(summary or {}),
        )
