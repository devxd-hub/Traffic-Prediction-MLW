"""File I/O utilities for ROADGUARD A.4 graph, GeoJSON, CSV, and matrix artifacts."""

from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
import pickle
from typing import Any, Dict, List, Optional, Tuple, Union

import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse

from .geo import geometry_to_wkt


def ensure_dir(path: Path) -> Path:
    """Create directory (and parents) if missing and return Path."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def _json_default(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable.")


def save_json(data: Any, path: Path) -> Path:
    """Serialize data (including dataclasses and Paths) cleanly to JSON."""
    target = Path(path)
    ensure_dir(target.parent)
    with open(target, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=_json_default)
    return target


def load_json(path: Path) -> Any:
    """Load JSON data from path, raising FileNotFoundError if absent."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"JSON file not found: {target}")
    with open(target, "r", encoding="utf-8") as handle:
        return json.load(handle)


def save_geojson(features: List[Dict[str, Any]], path: Path, crs: str = "EPSG:4326") -> Path:
    """Write a standard RFC 7946 GeoJSON FeatureCollection."""
    collection: Dict[str, Any] = {
        "type": "FeatureCollection",
        "name": Path(path).stem,
        "crs": {"type": "name", "properties": {"name": crs}},
        "features": features,
    }
    return save_json(collection, path)


def save_csv(df: pd.DataFrame, path: Path) -> Path:
    """Persist a Pandas DataFrame to CSV cleanly."""
    target = Path(path)
    ensure_dir(target.parent)
    df.to_csv(target, index=False)
    return target


def save_graph_pickle(graph: nx.MultiDiGraph, path: Path) -> Path:
    """Persist a NetworkX MultiDiGraph to disk via pickle."""
    if not isinstance(graph, nx.MultiDiGraph):
        raise TypeError(f"Expected nx.MultiDiGraph, got {type(graph).__name__}.")
    target = Path(path)
    ensure_dir(target.parent)
    with open(target, "wb") as handle:
        pickle.dump(graph, handle)
    return target


def load_graph_pickle(path: Path) -> nx.MultiDiGraph:
    """Load a persisted NetworkX MultiDiGraph from disk."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Graph pickle not found: {target}")
    with open(target, "rb") as handle:
        graph = pickle.load(handle)
    if not isinstance(graph, nx.MultiDiGraph):
        raise TypeError(f"Loaded object is not an nx.MultiDiGraph: {type(graph).__name__}.")
    return graph


def _encode_graphml_value(value: Any) -> Any:
    """Convert Python/Shapely attribute values into GraphML-compatible primitives."""
    if value is None:
        return None
    if isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (tuple, list)):
        return json.dumps(list(value))
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "wkt"):
        return geometry_to_wkt(value)
    return str(value)


def _decode_osm_way_id(raw: Any) -> Optional[Union[int, Tuple[int, ...]]]:
    if raw is None or raw == "":
        return None
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith("["):
            parsed = json.loads(text)
            return tuple(int(item) for item in parsed)
        return int(text)
    return int(raw)


def _parse_bool(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw)
    text = str(raw).strip().lower()
    if text in ("true", "1", "yes"):
        return True
    if text in ("false", "0", "no", ""):
        return False
    raise ValueError(f"Cannot parse boolean value from {raw!r}.")


def _decode_json_tuple(raw: Any, caster: Any) -> Optional[Tuple[Any, ...]]:
    if raw is None or raw == "":
        return None
    if isinstance(raw, (tuple, list)):
        return tuple(caster(x) for x in raw)
    if isinstance(raw, str) and raw.strip().startswith("["):
        return tuple(caster(x) for x in json.loads(raw))
    return None


def save_graph_graphml(graph: nx.MultiDiGraph, path: Path) -> Path:
    """Serialize a ROADGUARD MultiDiGraph to GraphML preserving IDs and typed attributes."""
    if not isinstance(graph, nx.MultiDiGraph):
        raise TypeError(f"Expected nx.MultiDiGraph, got {type(graph).__name__}.")

    safe_graph = nx.MultiDiGraph()
    for g_key, g_val in graph.graph.items():
        encoded = _encode_graphml_value(g_val)
        if encoded is not None:
            safe_graph.graph[g_key] = encoded

    for node_id, attrs in graph.nodes(data=True):
        clean_attrs: Dict[str, Any] = {}
        for k, v in attrs.items():
            encoded = _encode_graphml_value(v)
            if encoded is not None:
                clean_attrs[k] = encoded
        safe_graph.add_node(str(node_id), **clean_attrs)

    for u, v, key, attrs in graph.edges(keys=True, data=True):
        clean_attrs = {}
        for k, val in attrs.items():
            if k == "geometry":
                wkt = geometry_to_wkt(val)
                if wkt is not None:
                    clean_attrs["geometry_wkt"] = wkt
                continue
            encoded = _encode_graphml_value(val)
            if encoded is not None:
                clean_attrs[k] = encoded
        clean_attrs["edge_key"] = int(key)
        safe_graph.add_edge(str(u), str(v), key=int(key), **clean_attrs)

    target = Path(path)
    ensure_dir(target.parent)
    nx.write_graphml(safe_graph, target)
    return target


def load_graph_graphml(path: Path) -> nx.MultiDiGraph:
    """Load a ROADGUARD MultiDiGraph from GraphML and restore typed attributes."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"GraphML file not found: {target}")

    loaded = nx.read_graphml(target)
    graph = nx.MultiDiGraph()

    for g_key, g_val in loaded.graph.items():
        if g_key == "bounds":
            restored = _decode_json_tuple(g_val, float)
            graph.graph[g_key] = restored if restored is not None else g_val
        elif g_key in ("included_road_types", "excluded_road_types"):
            restored = _decode_json_tuple(g_val, str)
            graph.graph[g_key] = restored if restored is not None else ()
        elif g_key == "directed":
            graph.graph[g_key] = _parse_bool(g_val)
        else:
            graph.graph[g_key] = g_val

    for node_id, attrs in loaded.nodes(data=True):
        node_attrs = dict(attrs)
        if "osm_node_id" in node_attrs:
            node_attrs["osm_node_id"] = int(node_attrs["osm_node_id"])
        if "y" in node_attrs:
            node_attrs["y"] = float(node_attrs["y"])
        if "x" in node_attrs:
            node_attrs["x"] = float(node_attrs["x"])
        if "street_count" in node_attrs:
            node_attrs["street_count"] = int(node_attrs["street_count"])
        if "is_intersection" in node_attrs:
            node_attrs["is_intersection"] = _parse_bool(node_attrs["is_intersection"])
        if "in_degree" in node_attrs:
            node_attrs["in_degree"] = int(node_attrs["in_degree"])
        if "out_degree" in node_attrs:
            node_attrs["out_degree"] = int(node_attrs["out_degree"])
        graph.add_node(str(node_id), **node_attrs)

    edges_iter = (
        loaded.edges(keys=True, data=True)
        if loaded.is_multigraph()
        else ((u, v, 0, d) for u, v, d in loaded.edges(data=True))
    )
    for u, v, raw_key, attrs in edges_iter:
        edge_attrs = dict(attrs)
        key = int(edge_attrs.pop("edge_key", raw_key))
        if "osm_way_id" in edge_attrs:
            edge_attrs["osm_way_id"] = _decode_osm_way_id(edge_attrs["osm_way_id"])
        if "canonical_segment_idx" in edge_attrs:
            edge_attrs["canonical_segment_idx"] = int(edge_attrs["canonical_segment_idx"])
        if "length_m" in edge_attrs:
            edge_attrs["length_m"] = float(edge_attrs["length_m"])
        if "maxspeed_kph" in edge_attrs:
            edge_attrs["maxspeed_kph"] = float(edge_attrs["maxspeed_kph"])
        if "lanes" in edge_attrs:
            edge_attrs["lanes"] = int(edge_attrs["lanes"])
        if "oneway" in edge_attrs:
            edge_attrs["oneway"] = _parse_bool(edge_attrs["oneway"])
        graph.add_edge(str(u), str(v), key=key, **edge_attrs)

    return graph


def save_sparse_adjacency(matrix: sparse.spmatrix, path: Path) -> Path:
    """Save a SciPy sparse adjacency matrix in .npz format."""
    target = Path(path)
    ensure_dir(target.parent)
    sparse.save_npz(target, matrix.tocsr())
    return target


def load_sparse_adjacency(path: Path) -> sparse.csr_matrix:
    """Load a SciPy sparse adjacency matrix from .npz format."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Sparse adjacency file not found: {target}")
    return sparse.load_npz(target).tocsr()


def save_numpy_array(array: np.ndarray, path: Path) -> Path:
    """Save a NumPy array in .npy format."""
    target = Path(path)
    ensure_dir(target.parent)
    np.save(target, array)
    return target


def load_numpy_array(path: Path) -> np.ndarray:
    """Load a NumPy array from .npy format."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"NumPy array file not found: {target}")
    return np.load(target, allow_pickle=False)
