"""Deterministic identity utilities for ROADGUARD road-network graphs.

Preserves strict separation between:
- OSM node IDs (`osm_node_id`)
- OSM way IDs (`osm_way_id`)
- Graph edge IDs (`edge_id`)
- Canonical road-segment indices (`canonical_segment_idx`)
- External traffic sensor IDs (`sensor_id`)
"""

import hashlib
from typing import Dict, Iterable, Optional, Sequence, Tuple, Union


def make_node_id(
    osm_node_id: Optional[int] = None,
    fallback_coords: Optional[Tuple[float, float]] = None,
) -> str:
    """Create a stable internal node identifier.

    Uses `osm:<osm_node_id>` when an OSM node ID is present, or a deterministic
    coordinate hash (`node:<sha1_12>`) when building synthetic/non-OSM nodes.
    """
    if osm_node_id is not None:
        if isinstance(osm_node_id, bool) or not isinstance(osm_node_id, int) or osm_node_id <= 0:
            raise ValueError(f"osm_node_id must be a positive integer, got {osm_node_id!r}.")
        return f"osm_node:{osm_node_id}"

    if fallback_coords is not None:
        lat, lon = fallback_coords
        raw = f"{lat:.7f},{lon:.7f}".encode("utf-8")
        digest = hashlib.sha1(raw).hexdigest()[:12]
        return f"node:{digest}"

    raise ValueError("Provide either osm_node_id or fallback_coords to generate a node_id.")


def make_edge_id(
    u_node_id: str,
    v_node_id: str,
    key: int = 0,
    osm_way_id: Optional[Union[int, Tuple[int, ...]]] = None,
) -> str:
    """Create a deterministic graph edge identifier preserving multi-edge keys and source way ID."""
    if not u_node_id or not v_node_id:
        raise ValueError("u_node_id and v_node_id must be non-empty strings.")
    if isinstance(key, bool) or not isinstance(key, int) or key < 0:
        raise ValueError(f"key must be a non-negative integer, got {key!r}.")

    way_tag = ""
    if osm_way_id is not None:
        if isinstance(osm_way_id, tuple):
            way_str = "+".join(str(w) for w in osm_way_id)
        else:
            way_str = str(osm_way_id)
        way_tag = f":way:{way_str}"

    payload = f"{u_node_id}->{v_node_id}#k{key}{way_tag}".encode("utf-8")
    digest = hashlib.sha1(payload).hexdigest()[:12]
    return f"edge:{digest}:k{key}"


def make_intersection_id(node_id: str) -> str:
    """Create a stable intersection identifier linked to a graph node_id."""
    if not node_id or not node_id.strip():
        raise ValueError("node_id must be a non-empty string.")
    return f"int:{node_id}"


def normalize_sensor_id(raw_sensor_id: Union[str, int]) -> str:
    """Normalize an external traffic sensor identifier without conflating it with road IDs."""
    if raw_sensor_id is None or isinstance(raw_sensor_id, bool):
        raise ValueError(f"Invalid sensor identifier: {raw_sensor_id!r}")
    normalized = str(raw_sensor_id).strip()
    if not normalized:
        raise ValueError("sensor_id cannot be empty.")
    return normalized


def build_canonical_index_mapping(
    edge_ids: Iterable[str],
) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Build deterministic bidirectional mapping between edge_id and 0..E-1 canonical indices."""
    unique_sorted = sorted(set(edge_ids))
    edge_to_idx: Dict[str, int] = {edge_id: idx for idx, edge_id in enumerate(unique_sorted)}
    idx_to_edge: Dict[int, str] = {idx: edge_id for idx, edge_id in enumerate(unique_sorted)}
    return edge_to_idx, idx_to_edge
