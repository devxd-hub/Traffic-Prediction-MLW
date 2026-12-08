"""Road-network data acquisition and graph construction (A14).

Graph Convention:
- Representation: Directed `networkx.MultiDiGraph`.
- Nodes: Road intersections and segment endpoints (`node_id` as graph node key).
- Edges: Directed road segments `(u_node_id, v_node_id, key)` carrying
  `edge_id` (`road_id`), `canonical_segment_idx`, `osm_way_id`, `highway`,
  `length_m`, `oneway`, `maxspeed_kph`, `lanes`, `name`, `bridge`, `tunnel`,
  `access`, `junction`, `source`, and `geometry_wkt`.
- Bidirectional roads are represented as distinct directed edges `(u, v, key)`
  and `(v, u, key)`. Grade-separated roads (`bridge`, `tunnel`) and merely
  proximate roads are never artificially connected.
- Unavailable attributes remain `None` and are never fabricated.
"""

import hashlib
import json
import logging
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import networkx as nx
import pandas as pd

from .config import TrafficGraphConfig
from .schemas import GraphMetadata, IntersectionRecord, RoadEdgeRecord, RoadNodeRecord
from .utils.geo import (
    build_linestring_wkt,
    geometry_to_wkt,
    haversine_distance_m,
    is_valid_wgs84,
    linestring_length_m,
    parse_wkt_linestring_coords,
    require_shapely,
)
from .utils.ids import (
    build_canonical_index_mapping,
    make_edge_id,
    make_intersection_id,
    make_node_id,
)
from .utils.io import (
    ensure_dir,
    load_graph_graphml,
    load_graph_pickle,
    save_csv,
    save_geojson,
    save_graph_graphml,
    save_graph_pickle,
    save_json,
)

logger = logging.getLogger("roadguard.traffic.build_network")

_SPEED_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(mph|km/h|kmh|kph)?\s*$", re.IGNORECASE)
_INT_RE = re.compile(r"^\s*(\d+)\s*$")


class RoadNetworkExtractionError(RuntimeError):
    """Raised when road-network acquisition fails (network/API/bounds/dependency)."""


class EmptyRoadNetworkError(ValueError):
    """Raised when extracted or filtered road network contains zero nodes or edges."""


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and value.strip() in ("", "nan", "None", "null"):
        return True
    return False


def _parse_scalar_str(raw: Any) -> Optional[str]:
    if _is_missing(raw):
        return None
    if isinstance(raw, (list, tuple, set)):
        parts = [str(item).strip() for item in raw if not _is_missing(item)]
        return "; ".join(parts) if parts else None
    text = str(raw).strip()
    return text or None


def _parse_highway(raw: Any) -> Optional[str]:
    if _is_missing(raw):
        return None
    if isinstance(raw, (list, tuple)):
        parts = [str(item).strip().lower() for item in raw if not _is_missing(item)]
        return ";".join(parts) if parts else None
    return str(raw).strip().lower() or None


def _highway_tokens(highway: Optional[str]) -> Tuple[str, ...]:
    if not highway:
        return ()
    return tuple(tok.strip().lower() for tok in highway.split(";") if tok.strip())


def _is_edge_allowed(highway: Optional[str], config: TrafficGraphConfig) -> bool:
    tokens = _highway_tokens(highway)
    if not tokens:
        return False
    excluded = set(config.excluded_road_types)
    included = set(config.included_road_types)
    if any(tok in excluded for tok in tokens):
        return False
    return any(tok in included for tok in tokens)


def _parse_osm_way_id(raw: Any) -> Optional[Union[int, Tuple[int, ...]]]:
    if _is_missing(raw):
        return None
    if isinstance(raw, (list, tuple)):
        ways: List[int] = []
        for item in raw:
            if _is_missing(item):
                continue
            ways.append(int(item))
        if not ways:
            return None
        return ways[0] if len(ways) == 1 else tuple(ways)
    try:
        val = int(raw)
        return val if val > 0 else None
    except (TypeError, ValueError):
        return None


def _parse_oneway(
    raw: Any,
    junction: Optional[str] = None,
) -> Tuple[Optional[bool], bool]:
    """Return (oneway_bool_or_none, is_reversed_flag)."""
    if not _is_missing(raw):
        if isinstance(raw, bool):
            return raw, False
        text = str(raw).strip().lower()
        if text in ("yes", "true", "1"):
            return True, False
        if text == "-1":
            return True, True
        if text in ("no", "false", "0"):
            return False, False
    if junction and junction.lower() == "roundabout":
        return True, False
    return None, False


def _parse_maxspeed_kph(raw: Any) -> Optional[float]:
    if _is_missing(raw):
        return None
    candidates = raw if isinstance(raw, (list, tuple)) else [raw]
    parsed_values: List[float] = []
    for item in candidates:
        if _is_missing(item):
            continue
        if isinstance(item, (int, float)) and not isinstance(item, bool):
            val = float(item)
            if math.isfinite(val) and val > 0.0:
                parsed_values.append(val)
            continue
        match = _SPEED_RE.match(str(item))
        if match:
            speed = float(match.group(1))
            unit = (match.group(2) or "").lower()
            if speed <= 0.0:
                continue
            if unit == "mph":
                speed *= 1.60934
            parsed_values.append(round(speed, 2))
    if not parsed_values:
        return None
    return parsed_values[0]


def _parse_lanes(raw: Any) -> Optional[int]:
    if _is_missing(raw):
        return None
    candidates = raw if isinstance(raw, (list, tuple)) else [raw]
    for item in candidates:
        if _is_missing(item):
            continue
        if isinstance(item, int) and not isinstance(item, bool) and item > 0:
            return item
        match = _INT_RE.match(str(item))
        if match:
            val = int(match.group(1))
            if val > 0:
                return val
    return None


def _parse_length_m(raw: Any) -> Optional[float]:
    if _is_missing(raw):
        return None
    try:
        val = float(raw)
        if math.isfinite(val) and val > 0.0:
            return val
    except (TypeError, ValueError):
        pass
    return None


def _config_cache_key(config: TrafficGraphConfig) -> str:
    payload = {
        "region_name": config.region_name.strip().lower(),
        "extraction_mode": config.extraction_mode,
        "bounds": config.bounds.as_tuple() if config.bounds else None,
        "place_query": config.place_query,
        "polygon_wkt": config.polygon_wkt,
        "network_type": config.network_type,
        "included_road_types": list(config.included_road_types),
        "excluded_road_types": list(config.excluded_road_types),
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()[:16]


def get_cache_path(config: TrafficGraphConfig) -> Path:
    """Return deterministic cache file path for a TrafficGraphConfig."""
    slug = re.sub(r"[^a-z0-9]+", "_", config.region_name.strip().lower()).strip("_") or "region"
    key = _config_cache_key(config)
    return Path(config.cache_dir) / f"{slug}_{key}.pkl"


def load_cached_network(config: TrafficGraphConfig) -> Optional[nx.MultiDiGraph]:
    """Load a cached raw OSMnx MultiDiGraph if present on disk."""
    cache_path = get_cache_path(config)
    if not cache_path.exists():
        return None
    logger.info("Loading cached road network from %s", cache_path)
    return load_graph_pickle(cache_path)


def _require_osmnx() -> Any:
    try:
        import osmnx as ox  # type: ignore import-not-found
        return ox
    except ImportError as exc:
        raise RoadNetworkExtractionError(
            "OSMnx is required for road-network extraction. Install dependencies from pyproject.toml."
        ) from exc


def extract_road_network(
    config: TrafficGraphConfig,
    force_refresh: bool = False,
    osmnx_module: Any = None,
) -> nx.MultiDiGraph:
    """Acquire raw road-network MultiDiGraph from cache or OpenStreetMap via OSMnx."""
    if not force_refresh:
        cached = load_cached_network(config)
        if cached is not None:
            if cached.number_of_nodes() == 0 or cached.number_of_edges() == 0:
                raise EmptyRoadNetworkError(
                    f"Cached road network for '{config.region_name}' is empty."
                )
            return cached

    ox = osmnx_module if osmnx_module is not None else _require_osmnx()
    logger.info(
        "Extracting road network via OSMnx (region='%s', mode='%s', network_type='%s')",
        config.region_name,
        config.extraction_mode,
        config.network_type,
    )

    try:
        if config.extraction_mode == "place":
            raw_graph = ox.graph_from_place(
                config.place_query,
                network_type=config.network_type,
                simplify=True,
                retain_all=True,
            )
        elif config.extraction_mode == "bbox":
            assert config.bounds is not None
            raw_graph = ox.graph_from_bbox(
                bbox=config.bounds.as_osmnx_bbox(),
                network_type=config.network_type,
                simplify=True,
                retain_all=True,
            )
        elif config.extraction_mode == "polygon":
            assert config.polygon_wkt is not None
            shapely_geom = require_shapely()
            from shapely import wkt as shapely_wkt  # type: ignore import-not-found

            _ = shapely_geom  # ensure shapely available
            polygon = shapely_wkt.loads(config.polygon_wkt)
            raw_graph = ox.graph_from_polygon(
                polygon,
                network_type=config.network_type,
                simplify=True,
                retain_all=True,
            )
        else:
            raise RoadNetworkExtractionError(
                f"Unsupported extraction_mode: {config.extraction_mode}"
            )
    except (EmptyRoadNetworkError, RoadNetworkExtractionError):
        raise
    except (TimeoutError, ConnectionError, OSError) as exc:
        raise RoadNetworkExtractionError(
            f"Network/API error while extracting '{config.region_name}': {exc}"
        ) from exc
    except Exception as exc:
        raise RoadNetworkExtractionError(
            f"Failed to extract road network for '{config.region_name}': {exc}"
        ) from exc

    if not isinstance(raw_graph, nx.MultiDiGraph):
        raw_graph = nx.MultiDiGraph(raw_graph)

    if raw_graph.number_of_nodes() == 0 or raw_graph.number_of_edges() == 0:
        raise EmptyRoadNetworkError(
            f"Extraction returned empty road network for '{config.region_name}'."
        )

    cache_path = get_cache_path(config)
    save_graph_pickle(raw_graph, cache_path)
    logger.info("Cached extracted road network at %s", cache_path)
    return raw_graph


def create_empty_road_graph(config: TrafficGraphConfig) -> nx.MultiDiGraph:
    """Create an empty directed MultiDiGraph initialized with ROADGUARD metadata."""
    graph = nx.MultiDiGraph()
    graph.graph["region_name"] = config.region_name
    graph.graph["crs"] = config.crs
    graph.graph["projected_crs"] = config.projected_crs
    graph.graph["network_type"] = config.network_type
    graph.graph["extraction_mode"] = config.extraction_mode
    graph.graph["included_road_types"] = tuple(config.included_road_types)
    graph.graph["excluded_road_types"] = tuple(config.excluded_road_types)
    graph.graph["source"] = "openstreetmap"
    graph.graph["representation"] = "primal_multidigraph"
    graph.graph["directed"] = True
    if config.bounds is not None:
        graph.graph["bounds"] = config.bounds.as_tuple()
    return graph


def add_road_node(graph: nx.MultiDiGraph, node: RoadNodeRecord) -> str:
    """Insert a validated RoadNodeRecord into the MultiDiGraph and return its node_id."""
    if not isinstance(graph, nx.MultiDiGraph):
        raise TypeError(f"Expected nx.MultiDiGraph, got {type(graph).__name__}.")

    graph.add_node(
        node.node_id,
        node_id=node.node_id,
        osm_node_id=node.osm_node_id,
        y=node.lat,
        x=node.lon,
        is_intersection=node.is_intersection,
        street_count=node.street_count,
    )
    return node.node_id


def add_road_edge(
    graph: nx.MultiDiGraph,
    edge: RoadEdgeRecord,
) -> Tuple[str, str, int]:
    """Insert a validated directed RoadEdgeRecord into the MultiDiGraph."""
    if not isinstance(graph, nx.MultiDiGraph):
        raise TypeError(f"Expected nx.MultiDiGraph, got {type(graph).__name__}.")
    if edge.u_node_id not in graph:
        raise KeyError(f"Start node '{edge.u_node_id}' does not exist in graph.")
    if edge.v_node_id not in graph:
        raise KeyError(f"End node '{edge.v_node_id}' does not exist in graph.")
    for _, _, _, existing in graph.edges(keys=True, data=True):
        if existing.get("edge_id") == edge.edge_id:
            raise ValueError(f"Duplicate edge_id '{edge.edge_id}' in road graph.")

    assigned_key = graph.add_edge(
        edge.u_node_id,
        edge.v_node_id,
        key=edge.key,
        edge_id=edge.edge_id,
        road_id=edge.edge_id,
        canonical_segment_idx=edge.canonical_segment_idx,
        osm_way_id=edge.osm_way_id,
        highway=edge.highway,
        length_m=edge.length_m,
        oneway=edge.oneway,
        maxspeed_kph=edge.maxspeed_kph,
        lanes=edge.lanes,
        name=edge.name,
        geometry_wkt=edge.geometry_wkt,
        bridge=edge.bridge,
        tunnel=edge.tunnel,
        access=edge.access,
        junction=edge.junction,
        source=edge.source,
    )
    return (edge.u_node_id, edge.v_node_id, assigned_key)


def _node_id_from_raw(raw_node_key: Any, attrs: Dict[str, Any]) -> Tuple[str, Optional[int]]:
    raw_osm = attrs.get("osm_node_id", attrs.get("osmid", raw_node_key))
    if isinstance(raw_osm, int) and not isinstance(raw_osm, bool) and raw_osm > 0:
        return make_node_id(osm_node_id=raw_osm), raw_osm
    if isinstance(raw_osm, str) and raw_osm.isdigit() and int(raw_osm) > 0:
        osm_int = int(raw_osm)
        return make_node_id(osm_node_id=osm_int), osm_int
    lat = float(attrs["y"])
    lon = float(attrs["x"])
    return make_node_id(fallback_coords=(lat, lon)), None


def _compute_edge_geometry_and_length(
    raw_attrs: Dict[str, Any],
    u_lat: float,
    u_lon: float,
    v_lat: float,
    v_lon: float,
    reverse: bool = False,
) -> Tuple[str, float]:
    geom_wkt = geometry_to_wkt(raw_attrs.get("geometry_wkt", raw_attrs.get("geometry")))
    coords: List[Tuple[float, float]] = []
    if geom_wkt is not None:
        try:
            coords = parse_wkt_linestring_coords(geom_wkt)
        except ValueError:
            coords = []

    if len(coords) < 2:
        coords = [(u_lon, u_lat), (v_lon, v_lat)]
    if reverse:
        coords = list(reversed(coords))

    final_wkt = build_linestring_wkt(coords)
    length_m = _parse_length_m(raw_attrs.get("length_m", raw_attrs.get("length")))
    if length_m is None:
        length_m = round(linestring_length_m(coords), 3)
    return final_wkt, length_m


def _is_node_intersection(graph: nx.MultiDiGraph, node_id: str) -> bool:
    attrs = graph.nodes[node_id]
    street_count = attrs.get("street_count")
    if isinstance(street_count, int) and street_count >= 3:
        return True
    neighbors = set(graph.predecessors(node_id)).union(graph.successors(node_id))
    neighbors.discard(node_id)
    if len(neighbors) >= 3:
        return True
    if graph.in_degree(node_id) + graph.out_degree(node_id) >= 3 and len(neighbors) >= 2:
        # Handle junction where one road is one-way and merges/splits with another
        in_nbrs = set(graph.predecessors(node_id))
        out_nbrs = set(graph.successors(node_id))
        if len(in_nbrs) >= 2 or len(out_nbrs) >= 2:
            return True
    return False


def build_road_graph(
    raw_graph: nx.MultiDiGraph,
    config: TrafficGraphConfig,
) -> nx.MultiDiGraph:
    """Transform a raw OSMnx/NetworkX graph into a validated ROADGUARD MultiDiGraph."""
    if not isinstance(raw_graph, nx.MultiDiGraph):
        raw_graph = nx.MultiDiGraph(raw_graph)

    if raw_graph.number_of_nodes() == 0 or raw_graph.number_of_edges() == 0:
        raise EmptyRoadNetworkError(
            f"Cannot build road graph for '{config.region_name}': input graph is empty."
        )

    graph = create_empty_road_graph(config)
    node_map: Dict[Any, RoadNodeRecord] = {}
    seen_node_ids: set[str] = set()

    for raw_key, attrs in raw_graph.nodes(data=True):
        if "y" not in attrs or "x" not in attrs:
            raise ValueError(f"Node {raw_key!r} is missing required 'y'/'x' coordinates.")
        lat = float(attrs["y"])
        lon = float(attrs["x"])
        if not is_valid_wgs84(lat, lon):
            raise ValueError(f"Node {raw_key!r} has invalid WGS84 coordinates ({lat}, {lon}).")

        node_id, osm_node_id = _node_id_from_raw(raw_key, attrs)
        if node_id in seen_node_ids:
            raise ValueError(f"Duplicate node_id '{node_id}' detected in source road graph.")
        seen_node_ids.add(node_id)
        raw_sc = attrs.get("street_count")
        street_count = int(raw_sc) if isinstance(raw_sc, (int, float)) and not _is_missing(raw_sc) else None
        node_map[raw_key] = RoadNodeRecord(
            node_id=node_id,
            osm_node_id=osm_node_id,
            lat=lat,
            lon=lon,
            is_intersection=False,
            street_count=street_count,
        )

    pending_edges: List[RoadEdgeRecord] = []
    seen_directed_triplets: set[Tuple[str, str, int]] = set()
    used_node_ids: set[str] = set()

    for raw_u, raw_v, raw_key, attrs in raw_graph.edges(keys=True, data=True):
        highway = _parse_highway(attrs.get("highway"))
        if not _is_edge_allowed(highway, config):
            continue

        u_rec = node_map[raw_u]
        v_rec = node_map[raw_v]
        junction = _parse_scalar_str(attrs.get("junction"))
        oneway, is_reversed = _parse_oneway(attrs.get("oneway"), junction=junction)

        if is_reversed:
            u_rec, v_rec = v_rec, u_rec

        osm_way_id = _parse_osm_way_id(attrs.get("osm_way_id", attrs.get("osmid")))
        maxspeed_kph = _parse_maxspeed_kph(attrs.get("maxspeed_kph", attrs.get("maxspeed")))
        lanes = _parse_lanes(attrs.get("lanes"))
        name = _parse_scalar_str(attrs.get("name"))
        bridge = _parse_scalar_str(attrs.get("bridge"))
        tunnel = _parse_scalar_str(attrs.get("tunnel"))
        access = _parse_scalar_str(attrs.get("access"))
        source = _parse_scalar_str(attrs.get("source")) or "openstreetmap"

        geom_wkt, length_m = _compute_edge_geometry_and_length(
            attrs,
            u_rec.lat,
            u_rec.lon,
            v_rec.lat,
            v_rec.lon,
            reverse=is_reversed,
        )

        key = int(raw_key) if isinstance(raw_key, int) and raw_key >= 0 else 0
        while (u_rec.node_id, v_rec.node_id, key) in seen_directed_triplets:
            key += 1
        seen_directed_triplets.add((u_rec.node_id, v_rec.node_id, key))

        edge_id = make_edge_id(u_rec.node_id, v_rec.node_id, key=key, osm_way_id=osm_way_id)
        pending_edges.append(
            RoadEdgeRecord(
                edge_id=edge_id,
                u_node_id=u_rec.node_id,
                v_node_id=v_rec.node_id,
                key=key,
                osm_way_id=osm_way_id,
                highway=highway,
                length_m=length_m,
                oneway=oneway,
                maxspeed_kph=maxspeed_kph,
                lanes=lanes,
                name=name,
                geometry_wkt=geom_wkt,
                bridge=bridge,
                tunnel=tunnel,
                access=access,
                junction=junction,
                source=source,
            )
        )
        used_node_ids.add(u_rec.node_id)
        used_node_ids.add(v_rec.node_id)

        # Ensure bidirectional roads have reverse edge when source graph omitted it
        if oneway is False and not raw_graph.has_edge(raw_v, raw_u):
            rev_key = 0
            while (v_rec.node_id, u_rec.node_id, rev_key) in seen_directed_triplets:
                rev_key += 1
            seen_directed_triplets.add((v_rec.node_id, u_rec.node_id, rev_key))
            rev_wkt, rev_len = _compute_edge_geometry_and_length(
                attrs, u_rec.lat, u_rec.lon, v_rec.lat, v_rec.lon, reverse=True
            )
            rev_edge_id = make_edge_id(
                v_rec.node_id, u_rec.node_id, key=rev_key, osm_way_id=osm_way_id
            )
            pending_edges.append(
                RoadEdgeRecord(
                    edge_id=rev_edge_id,
                    u_node_id=v_rec.node_id,
                    v_node_id=u_rec.node_id,
                    key=rev_key,
                    osm_way_id=osm_way_id,
                    highway=highway,
                    length_m=rev_len,
                    oneway=False,
                    maxspeed_kph=maxspeed_kph,
                    lanes=lanes,
                    name=name,
                    geometry_wkt=rev_wkt,
                    bridge=bridge,
                    tunnel=tunnel,
                    access=access,
                    junction=junction,
                    source=source,
                )
            )

    if not pending_edges:
        raise EmptyRoadNetworkError(
            f"No road segments remained for '{config.region_name}' after applying road-type filters."
        )

    for node_rec in node_map.values():
        if node_rec.node_id in used_node_ids:
            add_road_node(graph, node_rec)

    edge_to_idx, _ = build_canonical_index_mapping(e.edge_id for e in pending_edges)
    for edge_rec in pending_edges:
        indexed = RoadEdgeRecord(
            edge_id=edge_rec.edge_id,
            u_node_id=edge_rec.u_node_id,
            v_node_id=edge_rec.v_node_id,
            key=edge_rec.key,
            canonical_segment_idx=edge_to_idx[edge_rec.edge_id],
            osm_way_id=edge_rec.osm_way_id,
            highway=edge_rec.highway,
            length_m=edge_rec.length_m,
            oneway=edge_rec.oneway,
            maxspeed_kph=edge_rec.maxspeed_kph,
            lanes=edge_rec.lanes,
            name=edge_rec.name,
            geometry_wkt=edge_rec.geometry_wkt,
            bridge=edge_rec.bridge,
            tunnel=edge_rec.tunnel,
            access=edge_rec.access,
            junction=edge_rec.junction,
            source=edge_rec.source,
        )
        add_road_edge(graph, indexed)

    # Compute node degrees and intersection status from constructed topology
    lats: List[float] = []
    lons: List[float] = []
    for node_id in graph.nodes:
        graph.nodes[node_id]["in_degree"] = graph.in_degree(node_id)
        graph.nodes[node_id]["out_degree"] = graph.out_degree(node_id)
        graph.nodes[node_id]["is_intersection"] = _is_node_intersection(graph, node_id)
        lats.append(float(graph.nodes[node_id]["y"]))
        lons.append(float(graph.nodes[node_id]["x"]))

    if lats and lons and "bounds" not in graph.graph:
        graph.graph["bounds"] = (min(lats), max(lats), min(lons), max(lons))

    logger.info(
        "Constructed road graph for '%s': %d nodes, %d directed edges",
        config.region_name,
        graph.number_of_nodes(),
        graph.number_of_edges(),
    )
    return graph


def build_road_network(
    config: TrafficGraphConfig,
    force_refresh: bool = False,
    osmnx_module: Any = None,
) -> nx.MultiDiGraph:
    """Acquire and construct the validated ROADGUARD road-network MultiDiGraph (A14)."""
    raw_graph = extract_road_network(
        config=config,
        force_refresh=force_refresh,
        osmnx_module=osmnx_module,
    )
    return build_road_graph(raw_graph=raw_graph, config=config)


def extract_road_segments(graph: nx.MultiDiGraph) -> List[RoadEdgeRecord]:
    """Extract sorted RoadEdgeRecord items from a ROADGUARD MultiDiGraph."""
    if not isinstance(graph, nx.MultiDiGraph):
        raise TypeError(f"Expected nx.MultiDiGraph, got {type(graph).__name__}.")

    segments: List[RoadEdgeRecord] = []
    for u, v, key, attrs in graph.edges(keys=True, data=True):
        edge_id = str(attrs.get("edge_id") or make_edge_id(str(u), str(v), key=int(key)))
        segments.append(
            RoadEdgeRecord(
                edge_id=edge_id,
                u_node_id=str(u),
                v_node_id=str(v),
                key=int(key),
                canonical_segment_idx=attrs.get("canonical_segment_idx"),
                osm_way_id=attrs.get("osm_way_id"),
                highway=attrs.get("highway"),
                length_m=attrs.get("length_m"),
                oneway=attrs.get("oneway"),
                maxspeed_kph=attrs.get("maxspeed_kph"),
                lanes=attrs.get("lanes"),
                name=attrs.get("name"),
                geometry_wkt=attrs.get("geometry_wkt"),
                bridge=attrs.get("bridge"),
                tunnel=attrs.get("tunnel"),
                access=attrs.get("access"),
                junction=attrs.get("junction"),
                source=str(attrs.get("source", "openstreetmap")),
            )
        )
    segments.sort(key=lambda rec: (rec.canonical_segment_idx or 0, rec.edge_id))
    return segments


def extract_intersections(graph: nx.MultiDiGraph) -> List[IntersectionRecord]:
    """Extract structured IntersectionRecord entities from a ROADGUARD MultiDiGraph."""
    if not isinstance(graph, nx.MultiDiGraph):
        raise TypeError(f"Expected nx.MultiDiGraph, got {type(graph).__name__}.")

    intersections: List[IntersectionRecord] = []
    for node_id, attrs in graph.nodes(data=True):
        is_inter = bool(attrs.get("is_intersection")) or _is_node_intersection(graph, str(node_id))
        if not is_inter:
            continue

        incoming_ids: List[str] = []
        outgoing_ids: List[str] = []
        missing_oneway = False
        has_bridge_or_tunnel = False
        has_roundabout = False
        parallel_pairs: set[Tuple[str, str]] = set()
        seen_pairs: set[Tuple[str, str]] = set()

        for u, v, key, e_attrs in graph.in_edges(node_id, keys=True, data=True):
            eid = str(e_attrs.get("edge_id") or make_edge_id(str(u), str(v), key=int(key)))
            incoming_ids.append(eid)
            if e_attrs.get("oneway") is None:
                missing_oneway = True
            if e_attrs.get("bridge") or e_attrs.get("tunnel"):
                has_bridge_or_tunnel = True
            if str(e_attrs.get("junction") or "").lower() == "roundabout":
                has_roundabout = True
            pair = (str(u), str(v))
            if pair in seen_pairs:
                parallel_pairs.add(pair)
            seen_pairs.add(pair)

        for u, v, key, e_attrs in graph.out_edges(node_id, keys=True, data=True):
            eid = str(e_attrs.get("edge_id") or make_edge_id(str(u), str(v), key=int(key)))
            outgoing_ids.append(eid)
            if e_attrs.get("oneway") is None:
                missing_oneway = True
            if e_attrs.get("bridge") or e_attrs.get("tunnel"):
                has_bridge_or_tunnel = True
            if str(e_attrs.get("junction") or "").lower() == "roundabout":
                has_roundabout = True
            pair = (str(u), str(v))
            if pair in seen_pairs:
                parallel_pairs.add(pair)
            seen_pairs.add(pair)

        neighbors = set(graph.predecessors(node_id)).union(graph.successors(node_id))
        has_self_loop = str(node_id) in neighbors
        neighbors.discard(node_id)

        street_count = attrs.get("street_count")
        is_complex = (
            (isinstance(street_count, int) and street_count >= 4)
            or len(neighbors) >= 4
            or has_roundabout
        )

        ambiguity_reasons: List[str] = []
        if street_count is None:
            ambiguity_reasons.append("missing street_count")
        if missing_oneway:
            ambiguity_reasons.append("incident edge missing oneway flag")
        if has_bridge_or_tunnel:
            ambiguity_reasons.append("grade-separated attribute on incident edge")
        if parallel_pairs:
            ambiguity_reasons.append("parallel multi-edges present")
        if has_self_loop:
            ambiguity_reasons.append("self-loop present")

        is_ambiguous = bool(ambiguity_reasons)
        intersections.append(
            IntersectionRecord(
                intersection_id=make_intersection_id(str(node_id)),
                node_id=str(node_id),
                osm_node_id=attrs.get("osm_node_id"),
                lat=float(attrs["y"]),
                lon=float(attrs["x"]),
                incoming_edge_ids=tuple(sorted(incoming_ids)),
                outgoing_edge_ids=tuple(sorted(outgoing_ids)),
                street_count=street_count,
                is_complex=is_complex,
                is_ambiguous=is_ambiguous,
                ambiguity_note="; ".join(ambiguity_reasons) if ambiguity_reasons else None,
            )
        )

    intersections.sort(key=lambda rec: rec.intersection_id)
    return intersections


def extract_graph_metadata(
    graph: nx.MultiDiGraph,
    region_name: Optional[str] = None,
) -> GraphMetadata:
    """Summarize metadata from a ROADGUARD road MultiDiGraph."""
    if not isinstance(graph, nx.MultiDiGraph):
        raise TypeError(f"Expected nx.MultiDiGraph, got {type(graph).__name__}.")

    intersection_count = sum(
        1 for _, attrs in graph.nodes(data=True) if attrs.get("is_intersection")
    )
    return GraphMetadata(
        region_name=region_name or str(graph.graph.get("region_name", "unknown")),
        graph_type="networkx.MultiDiGraph",
        crs=str(graph.graph.get("crs", "EPSG:4326")),
        network_type=str(graph.graph.get("network_type", "drive")),
        included_road_types=tuple(graph.graph.get("included_road_types", ())),
        excluded_road_types=tuple(graph.graph.get("excluded_road_types", ())),
        node_count=graph.number_of_nodes(),
        edge_count=graph.number_of_edges(),
        intersection_count=intersection_count,
        road_segment_count=graph.number_of_edges(),
        directed=graph.is_directed(),
        bounds=graph.graph.get("bounds"),
        source=str(graph.graph.get("source", "openstreetmap")),
    )


def save_road_network(
    graph: nx.MultiDiGraph,
    config: TrafficGraphConfig,
    output_dir: Optional[Path] = None,
) -> Dict[str, Path]:
    """Persist A14 graph and tabular/GeoJSON artifacts under datasets/processed/road_network/."""
    if not isinstance(graph, nx.MultiDiGraph):
        raise TypeError(f"Expected nx.MultiDiGraph, got {type(graph).__name__}.")

    target_dir = ensure_dir(Path(output_dir) if output_dir is not None else config.region_output_dir())
    crs = str(graph.graph.get("crs", config.crs))

    graphml_path = save_graph_graphml(graph, target_dir / "road_graph.graphml")

    # Nodes GeoJSON
    node_features: List[Dict[str, Any]] = []
    for node_id, attrs in sorted(graph.nodes(data=True), key=lambda item: str(item[0])):
        lon = float(attrs["x"])
        lat = float(attrs["y"])
        node_features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": {
                    "node_id": str(node_id),
                    "osm_node_id": attrs.get("osm_node_id"),
                    "is_intersection": bool(attrs.get("is_intersection", False)),
                    "street_count": attrs.get("street_count"),
                    "in_degree": attrs.get("in_degree", graph.in_degree(node_id)),
                    "out_degree": attrs.get("out_degree", graph.out_degree(node_id)),
                },
            }
        )
    nodes_geojson_path = save_geojson(node_features, target_dir / "road_nodes.geojson", crs=crs)

    # Segments GeoJSON & CSV
    segments = extract_road_segments(graph)
    segment_features: List[Dict[str, Any]] = []
    segment_rows: List[Dict[str, Any]] = []
    for seg in segments:
        coords: Sequence[Tuple[float, float]] = ()
        if seg.geometry_wkt:
            try:
                coords = parse_wkt_linestring_coords(seg.geometry_wkt)
            except ValueError:
                coords = ()
        if not coords:
            u_attrs = graph.nodes[seg.u_node_id]
            v_attrs = graph.nodes[seg.v_node_id]
            coords = [
                (float(u_attrs["x"]), float(u_attrs["y"])),
                (float(v_attrs["x"]), float(v_attrs["y"])),
            ]

        way_str = (
            ";".join(str(w) for w in seg.osm_way_id)
            if isinstance(seg.osm_way_id, tuple)
            else seg.osm_way_id
        )
        props = {
            "road_id": seg.road_id,
            "edge_id": seg.edge_id,
            "source_way_id": way_str,
            "start_node": seg.start_node,
            "end_node": seg.end_node,
            "edge_key": seg.key,
            "canonical_segment_idx": seg.canonical_segment_idx,
            "highway": seg.highway,
            "length_m": seg.length_m,
            "oneway": seg.oneway,
            "maxspeed_kph": seg.maxspeed_kph,
            "lanes": seg.lanes,
            "name": seg.name,
            "bridge": seg.bridge,
            "tunnel": seg.tunnel,
            "access": seg.access,
            "junction": seg.junction,
            "source": seg.source,
        }
        segment_features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[lon, lat] for lon, lat in coords],
                },
                "properties": props,
            }
        )
        segment_rows.append({**props, "geometry_wkt": seg.geometry_wkt})

    segments_geojson_path = save_geojson(
        segment_features, target_dir / "road_segments.geojson", crs=crs
    )
    segments_csv_path = save_csv(pd.DataFrame(segment_rows), target_dir / "road_segments.csv")

    # Intersections CSV
    intersections = extract_intersections(graph)
    intersection_rows = [
        {
            "intersection_id": inter.intersection_id,
            "node_id": inter.node_id,
            "osm_node_id": inter.osm_node_id,
            "lat": inter.lat,
            "lon": inter.lon,
            "connected_segment_count": inter.connected_segment_count,
            "connected_road_ids": ";".join(inter.connected_road_ids),
            "incoming_edge_ids": ";".join(inter.incoming_edge_ids),
            "outgoing_edge_ids": ";".join(inter.outgoing_edge_ids),
            "street_count": inter.street_count,
            "is_complex": inter.is_complex,
            "is_ambiguous": inter.is_ambiguous,
            "ambiguity_note": inter.ambiguity_note,
        }
        for inter in intersections
    ]
    intersection_columns = [
        "intersection_id",
        "node_id",
        "osm_node_id",
        "lat",
        "lon",
        "connected_segment_count",
        "connected_road_ids",
        "incoming_edge_ids",
        "outgoing_edge_ids",
        "street_count",
        "is_complex",
        "is_ambiguous",
        "ambiguity_note",
    ]
    intersections_csv_path = save_csv(
        pd.DataFrame(intersection_rows, columns=intersection_columns),
        target_dir / "intersections.csv",
    )

    # Metadata JSON
    metadata = extract_graph_metadata(graph, region_name=config.region_name)
    metadata_json_path = save_json(metadata, target_dir / "graph_metadata.json")

    return {
        "graphml": graphml_path,
        "road_nodes_geojson": nodes_geojson_path,
        "road_segments_geojson": segments_geojson_path,
        "road_segments_csv": segments_csv_path,
        "intersections_csv": intersections_csv_path,
        "graph_metadata_json": metadata_json_path,
    }


def load_road_network(graphml_path: Path) -> nx.MultiDiGraph:
    """Reload a persisted ROADGUARD road-network GraphML file."""
    return load_graph_graphml(graphml_path)
