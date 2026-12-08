"""Graph connectivity and adjacency construction (A15).

Relationship Definitions (kept strictly distinct):
1. geographic_proximity: Spatial closeness between coordinates regardless of road
   topology (e.g., an overpass above a tunnel is close but NOT connected).
2. topological_connectivity: Graph-theoretic reachability and shared-node incidence
   in the directed MultiDiGraph (weakly vs. strongly connected components).
3. road_segment_adjacency: Line-graph adjacency where road segment e1=(u->w) is
   adjacent to e2=(w->v) via shared junction node w. Primary road adjacency uses
   topological road-network connectivity, never proximity alone.
4. directional_connectivity: Travel-direction-preserving connectivity (e1 ends at w
   and e2 starts at w), yielding an asymmetric matrix in directed mode.
5. geographic_distance: Geodesic Haversine distance or Gaussian distance kernel
   between road midpoints (optional weighting, never replacing topology).

Edge-Index Convention:
`road_edge_index.npy` has shape (2, E_adj) with dtype int64:
- row 0 (`edge_index[0]`): `source_indices` (0..S-1 matching `road_segment_index.csv`)
- row 1 (`edge_index[1]`): `destination_indices` (0..S-1 matching `road_segment_index.csv`)
"""

from dataclasses import dataclass, field
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse

from .build_network import extract_road_segments
from .config import TrafficGraphConfig
from .schemas import AdjacencyRecord, RoadEdgeRecord
from .utils.geo import haversine_distance_m, parse_wkt_linestring_coords
from .utils.io import (
    ensure_dir,
    load_json,
    load_numpy_array,
    load_sparse_adjacency,
    save_csv,
    save_json,
    save_numpy_array,
    save_sparse_adjacency,
)

logger = logging.getLogger("roadguard.traffic.adjacency")

RELATIONSHIP_DEFINITIONS: Dict[str, str] = {
    "geographic_proximity": (
        "Straight-line closeness in geographic coordinates without verifying physical "
        "road junctions. Never used alone to infer road connectivity."
    ),
    "topological_connectivity": (
        "Graph-theoretic connectivity through shared intersection nodes in the MultiDiGraph "
        "(weakly connected ignoring direction; strongly connected respecting direction)."
    ),
    "road_segment_adjacency": (
        "Line-graph relationship between road segments sharing an intersection node. "
        "Respects grade separation (bridges/tunnels) as encoded in the A14 topology."
    ),
    "directional_connectivity": (
        "Travel-direction-preserving segment link (segment i ends at node w and segment j "
        "starts at node w), producing an asymmetric adjacency matrix when directed=True."
    ),
    "geographic_distance": (
        "Quantitative Haversine geodesic distance (meters) or Gaussian kernel weight "
        "between road-segment midpoints."
    ),
}

WEAK_VS_STRONG_EXPLANATION = (
    "Weakly connected components treat directed road segments as undirected links, "
    "identifying physically separated road sub-networks. Strongly connected components "
    "require mutual directed reachability (A can reach B AND B can reach A), so one-way "
    "roads, ramps, or sinks can split a weakly connected corridor into multiple strong components."
)


@dataclass
class AdjacencyArtifact:
    """Container for canonical road-network adjacency matrices and ID mappings."""

    matrix: sparse.csr_matrix
    edge_index: np.ndarray
    edge_to_idx: Dict[str, int]
    idx_to_edge: Dict[int, str]
    segments: List[RoadEdgeRecord] = field(default_factory=list)
    records: List[AdjacencyRecord] = field(default_factory=list)
    edge_attributes: List[Dict[str, Any]] = field(default_factory=list)
    connectivity_summary: Dict[str, Any] = field(default_factory=dict)
    directed: bool = True
    mode: str = "topological"
    include_self_loops: bool = False


def build_canonical_segment_index(
    graph: nx.MultiDiGraph,
) -> Tuple[List[RoadEdgeRecord], Dict[str, int], Dict[int, str]]:
    """Validate road references and establish deterministic 0..S-1 segment ordering."""
    if not isinstance(graph, nx.MultiDiGraph):
        raise TypeError(f"Expected nx.MultiDiGraph, got {type(graph).__name__}.")
    if graph.number_of_edges() == 0:
        raise ValueError("Cannot build adjacency: road graph contains zero edges.")

    raw_segments = extract_road_segments(graph)
    seen_ids: set[str] = set()
    for seg in raw_segments:
        if not seg.edge_id or not seg.edge_id.strip():
            raise ValueError("Encountered road segment with empty edge_id.")
        if seg.edge_id in seen_ids:
            raise ValueError(f"Duplicate road edge_id '{seg.edge_id}' in graph.")
        seen_ids.add(seg.edge_id)
        if seg.u_node_id not in graph or seg.v_node_id not in graph:
            raise ValueError(
                f"Road segment '{seg.edge_id}' references missing endpoint node(s): "
                f"{seg.u_node_id!r}, {seg.v_node_id!r}."
            )

    # Sort deterministically by edge_id so canonical indices are 100% reproducible
    sorted_segments = sorted(raw_segments, key=lambda rec: rec.edge_id)
    indexed_segments: List[RoadEdgeRecord] = []
    edge_to_idx: Dict[str, int] = {}
    idx_to_edge: Dict[int, str] = {}

    for idx, seg in enumerate(sorted_segments):
        if seg.canonical_segment_idx is not None and seg.canonical_segment_idx != idx:
            logger.debug(
                "Normalizing canonical_segment_idx for '%s' from %s to %d",
                seg.edge_id,
                seg.canonical_segment_idx,
                idx,
            )
        indexed = RoadEdgeRecord(
            edge_id=seg.edge_id,
            u_node_id=seg.u_node_id,
            v_node_id=seg.v_node_id,
            key=seg.key,
            canonical_segment_idx=idx,
            osm_way_id=seg.osm_way_id,
            highway=seg.highway,
            length_m=seg.length_m,
            oneway=seg.oneway,
            maxspeed_kph=seg.maxspeed_kph,
            lanes=seg.lanes,
            name=seg.name,
            geometry_wkt=seg.geometry_wkt,
            bridge=seg.bridge,
            tunnel=seg.tunnel,
            access=seg.access,
            junction=seg.junction,
            source=seg.source,
        )
        indexed_segments.append(indexed)
        edge_to_idx[indexed.edge_id] = idx
        idx_to_edge[idx] = indexed.edge_id

    return indexed_segments, edge_to_idx, idx_to_edge


def _segment_midpoint(graph: nx.MultiDiGraph, seg: RoadEdgeRecord) -> Tuple[float, float]:
    """Compute representative (lat, lon) midpoint for a road segment."""
    if seg.geometry_wkt:
        try:
            coords = parse_wkt_linestring_coords(seg.geometry_wkt)
            mid = coords[len(coords) // 2]
            return (mid[1], mid[0])
        except ValueError:
            pass
    u_attrs = graph.nodes[seg.u_node_id]
    v_attrs = graph.nodes[seg.v_node_id]
    return (
        0.5 * (float(u_attrs["y"]) + float(v_attrs["y"])),
        0.5 * (float(u_attrs["x"]) + float(v_attrs["x"])),
    )


def _compute_segment_connectivity_maps(
    segments: List[RoadEdgeRecord],
    directed: bool,
) -> Tuple[Dict[int, List[Tuple[int, Optional[str]]]], Dict[int, List[int]]]:
    """Build outgoing and incoming neighbor index lists via shared intersection nodes."""
    by_start_node: Dict[str, List[int]] = {}
    by_end_node: Dict[str, List[int]] = {}
    for idx, seg in enumerate(segments):
        by_start_node.setdefault(seg.u_node_id, []).append(idx)
        by_end_node.setdefault(seg.v_node_id, []).append(idx)

    outgoing: Dict[int, List[Tuple[int, Optional[str]]]] = {i: [] for i in range(len(segments))}
    incoming: Dict[int, List[int]] = {i: [] for i in range(len(segments))}

    if directed:
        for i, seg_i in enumerate(segments):
            via_node = seg_i.v_node_id
            for j in by_start_node.get(via_node, ()):
                if i == j:
                    continue
                outgoing[i].append((j, via_node))
                incoming[j].append(i)
    else:
        for i, seg_i in enumerate(segments):
            seen_neighbors: Dict[int, str] = {}
            for node_id in (seg_i.u_node_id, seg_i.v_node_id):
                for j in by_start_node.get(node_id, ()):
                    if j != i and j not in seen_neighbors:
                        seen_neighbors[j] = node_id
                for j in by_end_node.get(node_id, ()):
                    if j != i and j not in seen_neighbors:
                        seen_neighbors[j] = node_id
            for j, via_node in sorted(seen_neighbors.items()):
                outgoing[i].append((j, via_node))
                incoming[j].append(i)

    return outgoing, incoming


def compute_connectivity_summary(
    graph: nx.MultiDiGraph,
    segments: List[RoadEdgeRecord],
    adjacency_matrix: sparse.csr_matrix,
    directed: bool,
    mode: str,
    include_self_loops: bool,
) -> Dict[str, Any]:
    """Compute node-level and segment-level weak/strong components, isolates, and degrees."""
    # Node-level components on MultiDiGraph
    weak_node_comps = sorted((len(c) for c in nx.weakly_connected_components(graph)), reverse=True)
    strong_node_comps = sorted(
        (len(c) for c in nx.strongly_connected_components(graph)), reverse=True
    )
    isolated_nodes = sorted(str(n) for n in nx.isolates(graph))

    # Segment-level graph from adjacency matrix (ignoring diagonal self-loops for isolate/degree checks)
    seg_graph = nx.DiGraph()
    for idx in range(len(segments)):
        seg_graph.add_node(idx, road_id=segments[idx].edge_id)

    coo = adjacency_matrix.tocoo()
    for r, c, w in zip(coo.row, coo.col, coo.data):
        if int(r) == int(c) or float(w) <= 0.0:
            continue
        seg_graph.add_edge(int(r), int(c), weight=float(w))

    weak_seg_comps = sorted(
        (len(c) for c in nx.weakly_connected_components(seg_graph)), reverse=True
    )
    strong_seg_comps = sorted(
        (len(c) for c in nx.strongly_connected_components(seg_graph)), reverse=True
    )
    isolated_segments = [
        segments[idx].edge_id for idx in sorted(nx.isolates(seg_graph))
    ]

    in_degrees = [int(seg_graph.in_degree(i)) for i in range(len(segments))]
    out_degrees = [int(seg_graph.out_degree(i)) for i in range(len(segments))]

    return {
        "relationship_definitions": RELATIONSHIP_DEFINITIONS,
        "weak_vs_strong_explanation": WEAK_VS_STRONG_EXPLANATION,
        "configuration": {
            "mode": mode,
            "directed": directed,
            "include_self_loops": include_self_loops,
            "matrix_shape": [len(segments), len(segments)],
            "nonzero_entries": int(adjacency_matrix.nnz),
            "edge_index_convention": "[source_indices, destination_indices]",
            "ordering_rule": "Deterministic lexicographical sort by road_id (edge_id) -> 0..S-1",
        },
        "node_graph_connectivity": {
            "total_nodes": graph.number_of_nodes(),
            "weakly_connected_components_count": len(weak_node_comps),
            "weakly_connected_component_sizes": weak_node_comps,
            "strongly_connected_components_count": len(strong_node_comps),
            "strongly_connected_component_sizes": strong_node_comps,
            "disconnected_regions_count": max(0, len(weak_node_comps) - 1),
            "isolated_nodes_count": len(isolated_nodes),
            "isolated_nodes": isolated_nodes,
        },
        "segment_graph_connectivity": {
            "total_road_segments": len(segments),
            "weakly_connected_components_count": len(weak_seg_comps),
            "weakly_connected_component_sizes": weak_seg_comps,
            "strongly_connected_components_count": len(strong_seg_comps),
            "strongly_connected_component_sizes": strong_seg_comps,
            "disconnected_regions_count": max(0, len(weak_seg_comps) - 1),
            "isolated_road_segments_count": len(isolated_segments),
            "isolated_road_segments": isolated_segments,
            "incoming_degree_summary": {
                "min": min(in_degrees) if in_degrees else 0,
                "max": max(in_degrees) if in_degrees else 0,
                "mean": round(sum(in_degrees) / len(in_degrees), 4) if in_degrees else 0.0,
            },
            "outgoing_degree_summary": {
                "min": min(out_degrees) if out_degrees else 0,
                "max": max(out_degrees) if out_degrees else 0,
                "mean": round(sum(out_degrees) / len(out_degrees), 4) if out_degrees else 0.0,
            },
        },
    }


def build_road_adjacency(
    graph: nx.MultiDiGraph,
    config: TrafficGraphConfig,
) -> AdjacencyArtifact:
    """Build ML-compatible road-segment adjacency structures from an A14 MultiDiGraph (A15)."""
    adj_cfg = config.adjacency
    segments, edge_to_idx, idx_to_edge = build_canonical_segment_index(graph)
    num_segments = len(segments)
    midpoints = [_segment_midpoint(graph, seg) for seg in segments]

    rows: List[int] = []
    cols: List[int] = []
    weights: List[float] = []
    records: List[AdjacencyRecord] = []
    edge_attributes: List[Dict[str, Any]] = []

    if adj_cfg.mode in ("topological", "hybrid"):
        outgoing_map, _ = _compute_segment_connectivity_maps(segments, directed=adj_cfg.directed)
        for i in range(num_segments):
            for j, via_node_id in sorted(outgoing_map[i], key=lambda item: item[0]):
                lat_i, lon_i = midpoints[i]
                lat_j, lon_j = midpoints[j]
                dist_m = round(haversine_distance_m(lat_i, lon_i, lat_j, lon_j), 3)
                if adj_cfg.mode == "topological":
                    weight = 1.0
                else:
                    weight = math.exp(-((dist_m / adj_cfg.sigma_m) ** 2))

                if weight < adj_cfg.min_weight or weight <= 0.0:
                    continue

                rows.append(i)
                cols.append(j)
                weights.append(weight)
                records.append(
                    AdjacencyRecord(
                        source_idx=i,
                        target_idx=j,
                        source_edge_id=segments[i].edge_id,
                        target_edge_id=segments[j].edge_id,
                        weight=weight,
                        relationship_type=adj_cfg.mode,
                        directed=adj_cfg.directed,
                    )
                )
                edge_attributes.append(
                    {
                        "source_idx": i,
                        "target_idx": j,
                        "source_road_id": segments[i].edge_id,
                        "target_road_id": segments[j].edge_id,
                        "weight": weight,
                        "relationship_type": adj_cfg.mode,
                        "directed": adj_cfg.directed,
                        "via_node_id": via_node_id,
                        "midpoint_distance_m": dist_m,
                    }
                )
    elif adj_cfg.mode == "distance":
        for i in range(num_segments):
            lat_i, lon_i = midpoints[i]
            for j in range(num_segments):
                if i == j:
                    continue
                lat_j, lon_j = midpoints[j]
                dist_m = round(haversine_distance_m(lat_i, lon_i, lat_j, lon_j), 3)
                if dist_m > adj_cfg.distance_threshold_m:
                    continue
                weight = math.exp(-((dist_m / adj_cfg.sigma_m) ** 2))
                if weight < adj_cfg.min_weight or weight <= 0.0:
                    continue
                rows.append(i)
                cols.append(j)
                weights.append(weight)
                records.append(
                    AdjacencyRecord(
                        source_idx=i,
                        target_idx=j,
                        source_edge_id=segments[i].edge_id,
                        target_edge_id=segments[j].edge_id,
                        weight=weight,
                        relationship_type="distance",
                        directed=False,
                    )
                )
                edge_attributes.append(
                    {
                        "source_idx": i,
                        "target_idx": j,
                        "source_road_id": segments[i].edge_id,
                        "target_road_id": segments[j].edge_id,
                        "weight": weight,
                        "relationship_type": "distance",
                        "directed": False,
                        "via_node_id": None,
                        "midpoint_distance_m": dist_m,
                    }
                )

    if adj_cfg.include_self_loops:
        existing_pairs = set(zip(rows, cols))
        for i in range(num_segments):
            if (i, i) not in existing_pairs:
                rows.append(i)
                cols.append(i)
                weights.append(1.0)
                records.append(
                    AdjacencyRecord(
                        source_idx=i,
                        target_idx=i,
                        source_edge_id=segments[i].edge_id,
                        target_edge_id=segments[i].edge_id,
                        weight=1.0,
                        relationship_type=adj_cfg.mode,
                        directed=adj_cfg.directed,
                    )
                )
                edge_attributes.append(
                    {
                        "source_idx": i,
                        "target_idx": i,
                        "source_road_id": segments[i].edge_id,
                        "target_road_id": segments[i].edge_id,
                        "weight": 1.0,
                        "relationship_type": adj_cfg.mode,
                        "directed": adj_cfg.directed,
                        "via_node_id": None,
                        "midpoint_distance_m": 0.0,
                    }
                )

    # Sort all entries by (source_idx, target_idx) for deterministic matrix & edge_index ordering
    if rows:
        order = sorted(range(len(rows)), key=lambda k: (rows[k], cols[k]))
        rows = [rows[k] for k in order]
        cols = [cols[k] for k in order]
        weights = [weights[k] for k in order]
        records = [records[k] for k in order]
        edge_attributes = [edge_attributes[k] for k in order]

    matrix = sparse.csr_matrix(
        (np.asarray(weights, dtype=np.float64), (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64))),
        shape=(num_segments, num_segments),
    )
    edge_index = np.vstack(
        [np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)]
    ) if rows else np.zeros((2, 0), dtype=np.int64)

    connectivity_summary = compute_connectivity_summary(
        graph=graph,
        segments=segments,
        adjacency_matrix=matrix,
        directed=adj_cfg.directed if adj_cfg.mode != "distance" else False,
        mode=adj_cfg.mode,
        include_self_loops=adj_cfg.include_self_loops,
    )

    logger.info(
        "Built road adjacency for '%s': S=%d segments, E_adj=%d links (mode=%s, directed=%s)",
        config.region_name,
        num_segments,
        edge_index.shape[1],
        adj_cfg.mode,
        adj_cfg.directed,
    )

    return AdjacencyArtifact(
        matrix=matrix,
        edge_index=edge_index,
        edge_to_idx=edge_to_idx,
        idx_to_edge=idx_to_edge,
        segments=segments,
        records=records,
        edge_attributes=edge_attributes,
        connectivity_summary=connectivity_summary,
        directed=adj_cfg.directed if adj_cfg.mode != "distance" else False,
        mode=adj_cfg.mode,
        include_self_loops=adj_cfg.include_self_loops,
    )


def save_road_adjacency(
    artifact: AdjacencyArtifact,
    config: TrafficGraphConfig,
    output_dir: Optional[Path] = None,
) -> Dict[str, Path]:
    """Persist A15 ML-ready adjacency artifacts to disk."""
    target_dir = ensure_dir(Path(output_dir) if output_dir is not None else config.region_output_dir())

    adj_npz_path = save_sparse_adjacency(artifact.matrix, target_dir / "road_adjacency_matrix.npz")
    edge_index_path = save_numpy_array(artifact.edge_index, target_dir / "road_edge_index.npy")

    # Compute per-segment incoming/outgoing neighbor degrees from the sparse matrix
    mat_no_diag = artifact.matrix.copy()
    mat_no_diag.setdiag(0.0)
    mat_no_diag.eliminate_zeros()
    out_deg = np.diff(mat_no_diag.tocsr().indptr)
    in_deg = np.diff(mat_no_diag.tocsc().indptr)

    segment_index_rows = [
        {
            "canonical_segment_idx": seg.canonical_segment_idx,
            "road_id": seg.edge_id,
            "edge_id": seg.edge_id,
            "start_node": seg.u_node_id,
            "end_node": seg.v_node_id,
            "edge_key": seg.key,
            "source_way_id": (
                ";".join(str(w) for w in seg.osm_way_id)
                if isinstance(seg.osm_way_id, tuple)
                else seg.osm_way_id
            ),
            "highway": seg.highway,
            "oneway": seg.oneway,
            "length_m": seg.length_m,
            "incoming_degree": int(in_deg[idx]),
            "outgoing_degree": int(out_deg[idx]),
            "is_isolated_segment": bool(in_deg[idx] == 0 and out_deg[idx] == 0),
        }
        for idx, seg in enumerate(artifact.segments)
    ]
    segment_index_path = save_csv(
        pd.DataFrame(segment_index_rows), target_dir / "road_segment_index.csv"
    )

    edge_attr_cols = [
        "source_idx",
        "target_idx",
        "source_road_id",
        "target_road_id",
        "weight",
        "relationship_type",
        "directed",
        "via_node_id",
        "midpoint_distance_m",
    ]
    edge_attr_path = save_csv(
        pd.DataFrame(artifact.edge_attributes, columns=edge_attr_cols),
        target_dir / "road_edge_attributes.csv",
    )

    connectivity_path = save_json(
        artifact.connectivity_summary, target_dir / "road_connectivity.json"
    )

    return {
        "road_adjacency_matrix_npz": adj_npz_path,
        "road_edge_index_npy": edge_index_path,
        "road_edge_attributes_csv": edge_attr_path,
        "road_segment_index_csv": segment_index_path,
        "road_connectivity_json": connectivity_path,
    }


def load_road_adjacency(directory: Path) -> Dict[str, Any]:
    """Reload persisted A15 adjacency artifacts from directory."""
    target_dir = Path(directory)
    matrix = load_sparse_adjacency(target_dir / "road_adjacency_matrix.npz")
    edge_index = load_numpy_array(target_dir / "road_edge_index.npy")
    segment_index_df = pd.read_csv(target_dir / "road_segment_index.csv")
    edge_attributes_df = pd.read_csv(target_dir / "road_edge_attributes.csv")
    connectivity = load_json(target_dir / "road_connectivity.json")
    return {
        "matrix": matrix,
        "edge_index": edge_index,
        "segment_index": segment_index_df,
        "edge_attributes": edge_attributes_df,
        "connectivity": connectivity,
    }
