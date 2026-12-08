"""Graph data validation engine for ROADGUARD A.4 (A16).

Validates the A14 road MultiDiGraph, A15 adjacency/index artifacts, and optional
sensor-to-road mappings across seven verification categories:
1. Entity validation
2. Connectivity validation
3. Directionality validation
4. Adjacency validation
5. Geometry & CRS validation
6. Sensor mapping validation
7. ML compatibility & artifact availability validation
"""

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
from scipy import sparse

from .adjacency import AdjacencyArtifact, build_canonical_segment_index
from .build_network import extract_intersections, extract_road_segments
from .config import TrafficGraphConfig
from .schemas import SensorMappingRecord, ValidationIssue, ValidationResult
from .utils.geo import haversine_distance_m, is_valid_wgs84, parse_wkt_linestring_coords, point_in_bounds

logger = logging.getLogger("roadguard.traffic.validate_graph")

REQUIRED_ARTIFACT_FILES: Tuple[str, ...] = (
    "road_graph.graphml",
    "road_nodes.geojson",
    "road_segments.geojson",
    "road_segments.csv",
    "intersections.csv",
    "graph_metadata.json",
    "road_adjacency_matrix.npz",
    "road_edge_index.npy",
    "road_edge_attributes.csv",
    "road_segment_index.csv",
    "road_connectivity.json",
)


def _validate_entities(
    graph: nx.MultiDiGraph,
    issues: List[ValidationIssue],
    stats: Dict[str, Any],
) -> None:
    if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
        issues.append(
            ValidationIssue(
                rule_id="VAL-ENT-001",
                category="entities",
                severity="BLOCKING",
                message=(
                    f"Road graph is empty (nodes={graph.number_of_nodes()}, "
                    f"edges={graph.number_of_edges()})."
                ),
            )
        )
        return

    seen_osm_nodes: Dict[int, str] = {}
    duplicate_nodes: List[str] = []
    invalid_nodes: List[str] = []

    for node_id, attrs in graph.nodes(data=True):
        nid = str(node_id)
        if not nid.strip():
            invalid_nodes.append(nid)
            issues.append(
                ValidationIssue(
                    rule_id="VAL-ENT-002",
                    category="entities",
                    severity="BLOCKING",
                    message="Encountered node with empty node_id.",
                    entity_id=nid,
                )
            )
        if "node_id" in attrs and str(attrs["node_id"]) != nid:
            invalid_nodes.append(nid)
            issues.append(
                ValidationIssue(
                    rule_id="VAL-ENT-002",
                    category="entities",
                    severity="BLOCKING",
                    message=f"Node key '{nid}' mismatches stored node_id '{attrs['node_id']}'.",
                    entity_id=nid,
                )
            )
        osm_nid = attrs.get("osm_node_id")
        if osm_nid is not None:
            if isinstance(osm_nid, bool) or not isinstance(osm_nid, int) or osm_nid <= 0:
                invalid_nodes.append(nid)
                issues.append(
                    ValidationIssue(
                        rule_id="VAL-ENT-002",
                        category="entities",
                        severity="BLOCKING",
                        message=f"Invalid osm_node_id {osm_nid!r} on node '{nid}'.",
                        entity_id=nid,
                    )
                )
            elif osm_nid in seen_osm_nodes:
                duplicate_nodes.append(nid)
                issues.append(
                    ValidationIssue(
                        rule_id="VAL-ENT-002",
                        category="entities",
                        severity="BLOCKING",
                        message=f"Duplicate osm_node_id {osm_nid} shared by '{seen_osm_nodes[osm_nid]}' and '{nid}'.",
                        entity_id=nid,
                    )
                )
            else:
                seen_osm_nodes[osm_nid] = nid

    seen_edge_ids: set[str] = set()
    duplicate_edges: List[str] = []
    invalid_edges: List[str] = []
    missing_attrs_counts = {"highway": 0, "maxspeed_kph": 0, "lanes": 0, "name": 0, "oneway": 0}

    for u, v, key, attrs in graph.edges(keys=True, data=True):
        eid = attrs.get("edge_id")
        rid = attrs.get("road_id")
        if not eid or not str(eid).strip():
            invalid_edges.append(f"({u},{v},{key})")
            issues.append(
                ValidationIssue(
                    rule_id="VAL-ENT-003",
                    category="entities",
                    severity="BLOCKING",
                    message=f"Edge ({u}, {v}, {key}) is missing edge_id.",
                    entity_id=f"{u}->{v}:{key}",
                )
            )
            continue

        eid_str = str(eid)
        if rid is not None and str(rid) != eid_str:
            invalid_edges.append(eid_str)
            issues.append(
                ValidationIssue(
                    rule_id="VAL-ENT-003",
                    category="entities",
                    severity="BLOCKING",
                    message=f"Edge '{eid_str}' has mismatched road_id '{rid}'.",
                    entity_id=eid_str,
                )
            )

        if eid_str in seen_edge_ids:
            duplicate_edges.append(eid_str)
            issues.append(
                ValidationIssue(
                    rule_id="VAL-ENT-003",
                    category="entities",
                    severity="BLOCKING",
                    message=f"Duplicate edge_id/road_id '{eid_str}' detected in graph.",
                    entity_id=eid_str,
                )
            )
        seen_edge_ids.add(eid_str)

        length_m = attrs.get("length_m")
        if length_m is None or not isinstance(length_m, (int, float)) or not math.isfinite(length_m) or length_m < 0.0:
            invalid_edges.append(eid_str)
            issues.append(
                ValidationIssue(
                    rule_id="VAL-ENT-004",
                    category="entities",
                    severity="BLOCKING",
                    message=f"Edge '{eid_str}' has invalid or missing length_m={length_m!r}.",
                    entity_id=eid_str,
                )
            )

        maxspeed = attrs.get("maxspeed_kph")
        if maxspeed is not None and (not isinstance(maxspeed, (int, float)) or not math.isfinite(maxspeed) or maxspeed <= 0.0):
            invalid_edges.append(eid_str)
            issues.append(
                ValidationIssue(
                    rule_id="VAL-ENT-004",
                    category="entities",
                    severity="BLOCKING",
                    message=f"Edge '{eid_str}' has invalid maxspeed_kph={maxspeed!r}.",
                    entity_id=eid_str,
                )
            )

        lanes = attrs.get("lanes")
        if lanes is not None and (isinstance(lanes, bool) or not isinstance(lanes, int) or lanes <= 0):
            invalid_edges.append(eid_str)
            issues.append(
                ValidationIssue(
                    rule_id="VAL-ENT-004",
                    category="entities",
                    severity="BLOCKING",
                    message=f"Edge '{eid_str}' has invalid lanes={lanes!r}.",
                    entity_id=eid_str,
                )
            )

        for field_name in missing_attrs_counts:
            if attrs.get(field_name) is None:
                missing_attrs_counts[field_name] += 1

    if missing_attrs_counts["highway"] > 0:
        issues.append(
            ValidationIssue(
                rule_id="VAL-ENT-005",
                category="entities",
                severity="WARNING",
                message=f"{missing_attrs_counts['highway']} edge(s) are missing highway classification.",
            )
        )

    stats["entities"] = {
        "total_nodes": graph.number_of_nodes(),
        "total_edges": graph.number_of_edges(),
        "duplicate_nodes": sorted(set(duplicate_nodes)),
        "duplicate_edges": sorted(set(duplicate_edges)),
        "invalid_nodes": sorted(set(invalid_nodes)),
        "invalid_edges": sorted(set(invalid_edges)),
        "missing_attribute_counts": missing_attrs_counts,
    }


def _validate_connectivity(
    graph: nx.MultiDiGraph,
    issues: List[ValidationIssue],
    stats: Dict[str, Any],
) -> None:
    if graph.number_of_nodes() == 0:
        stats["connectivity"] = {}
        return

    weak_comps = sorted((len(c) for c in nx.weakly_connected_components(graph)), reverse=True)
    strong_comps = sorted((len(c) for c in nx.strongly_connected_components(graph)), reverse=True)
    isolated_nodes = sorted(str(n) for n in nx.isolates(graph))

    if len(weak_comps) > 1:
        issues.append(
            ValidationIssue(
                rule_id="VAL-CON-002",
                category="connectivity",
                severity="WARNING",
                message=(
                    f"Road graph has {len(weak_comps)} weakly connected components "
                    f"(sizes={weak_comps}); separate areas or grade-separated fragments exist."
                ),
            )
        )

    if isolated_nodes:
        issues.append(
            ValidationIssue(
                rule_id="VAL-CON-003",
                category="connectivity",
                severity="WARNING",
                message=f"Detected {len(isolated_nodes)} isolated node(s) with zero incident edges.",
            )
        )

    self_loops = list(nx.selfloop_edges(graph, keys=True))
    if self_loops:
        issues.append(
            ValidationIssue(
                rule_id="VAL-CON-001",
                category="connectivity",
                severity="WARNING",
                message=f"Graph contains {len(self_loops)} self-loop edge(s).",
            )
        )

    for node_id, attrs in graph.nodes(data=True):
        if "in_degree" in attrs and int(attrs["in_degree"]) != graph.in_degree(node_id):
            issues.append(
                ValidationIssue(
                    rule_id="VAL-CON-004",
                    category="connectivity",
                    severity="WARNING",
                    message=f"Stored in_degree on node '{node_id}' disagrees with graph topology.",
                    entity_id=str(node_id),
                )
            )
        if "out_degree" in attrs and int(attrs["out_degree"]) != graph.out_degree(node_id):
            issues.append(
                ValidationIssue(
                    rule_id="VAL-CON-004",
                    category="connectivity",
                    severity="WARNING",
                    message=f"Stored out_degree on node '{node_id}' disagrees with graph topology.",
                    entity_id=str(node_id),
                )
            )

    intersections = extract_intersections(graph)
    stats["connectivity"] = {
        "weakly_connected_components_count": len(weak_comps),
        "weakly_connected_component_sizes": weak_comps,
        "strongly_connected_components_count": len(strong_comps),
        "strongly_connected_component_sizes": strong_comps,
        "disconnected_components_count": max(0, len(weak_comps) - 1),
        "isolated_nodes_count": len(isolated_nodes),
        "isolated_nodes": isolated_nodes,
        "self_loops_count": len(self_loops),
        "intersections_count": len(intersections),
        "complex_intersections_count": sum(1 for i in intersections if i.is_complex),
        "ambiguous_intersections_count": sum(1 for i in intersections if i.is_ambiguous),
    }


def _validate_directionality(
    graph: nx.MultiDiGraph,
    issues: List[ValidationIssue],
    stats: Dict[str, Any],
) -> None:
    if not isinstance(graph, nx.MultiDiGraph) or not graph.is_directed():
        issues.append(
            ValidationIssue(
                rule_id="VAL-DIR-001",
                category="directionality",
                severity="BLOCKING",
                message="Road graph must be a directed networkx.MultiDiGraph.",
            )
        )
        stats["directionality"] = {}
        return

    oneway_true = 0
    oneway_false = 0
    oneway_missing = 0
    missing_reverse_edges = 0
    oneway_reverse_conflicts = 0

    for u, v, _, attrs in graph.edges(keys=True, data=True):
        eid = str(attrs.get("edge_id", f"{u}->{v}"))
        oneway = attrs.get("oneway")
        if oneway is True:
            oneway_true += 1
            if graph.has_edge(v, u):
                # Check if reverse edge has identical osm_way_id and oneway=True
                way_id = attrs.get("osm_way_id")
                for _, rev_attrs in graph[v][u].items():
                    if way_id is not None and rev_attrs.get("osm_way_id") == way_id and rev_attrs.get("oneway") is True:
                        oneway_reverse_conflicts += 1
                        issues.append(
                            ValidationIssue(
                                rule_id="VAL-DIR-002",
                                category="directionality",
                                severity="BLOCKING",
                                message=(
                                    f"Directional contradiction: one-way edge '{eid}' (osm_way_id={way_id}) "
                                    f"also has an opposite one-way edge on the same way."
                                ),
                                entity_id=eid,
                            )
                        )
        elif oneway is False:
            oneway_false += 1
            if not graph.has_edge(v, u):
                missing_reverse_edges += 1
                issues.append(
                    ValidationIssue(
                        rule_id="VAL-DIR-002",
                        category="directionality",
                        severity="BLOCKING",
                        message=(
                            f"Bidirectional edge '{eid}' (oneway=False) is missing its "
                            f"reverse directed edge ({v} -> {u})."
                        ),
                        entity_id=eid,
                    )
                )
        elif oneway is None:
            oneway_missing += 1
        else:
            issues.append(
                ValidationIssue(
                    rule_id="VAL-DIR-002",
                    category="directionality",
                    severity="BLOCKING",
                    message=f"Edge '{eid}' has invalid oneway value {oneway!r}.",
                    entity_id=eid,
                )
            )

    if oneway_missing > 0:
        issues.append(
            ValidationIssue(
                rule_id="VAL-DIR-003",
                category="directionality",
                severity="WARNING",
                message=f"{oneway_missing} edge(s) are missing explicit 'oneway' directionality flag.",
            )
        )

    stats["directionality"] = {
        "oneway_true_count": oneway_true,
        "oneway_false_count": oneway_false,
        "oneway_missing_count": oneway_missing,
        "missing_reverse_bidirectional_edges": missing_reverse_edges,
        "oneway_reverse_way_conflicts": oneway_reverse_conflicts,
    }


def _validate_adjacency(
    graph: nx.MultiDiGraph,
    adjacency: Optional[AdjacencyArtifact],
    issues: List[ValidationIssue],
    stats: Dict[str, Any],
) -> None:
    if adjacency is None:
        issues.append(
            ValidationIssue(
                rule_id="VAL-ADJ-000",
                category="adjacency",
                severity="INFO",
                message="AdjacencyArtifact was not supplied; skipping adjacency validation.",
            )
        )
        stats["adjacency"] = {"validated": False}
        return

    num_edges = graph.number_of_edges()
    mat = adjacency.matrix
    if not sparse.issparse(mat):
        issues.append(
            ValidationIssue(
                rule_id="VAL-ADJ-001",
                category="adjacency",
                severity="BLOCKING",
                message=f"Adjacency matrix must be a SciPy sparse matrix, got {type(mat).__name__}.",
            )
        )
        stats["adjacency"] = {"validated": True, "passed": False}
        return

    if mat.shape != (num_edges, num_edges):
        issues.append(
            ValidationIssue(
                rule_id="VAL-ADJ-001",
                category="adjacency",
                severity="BLOCKING",
                message=f"Adjacency matrix shape {mat.shape} does not match graph edge count ({num_edges}, {num_edges}).",
            )
        )

    if mat.nnz > 0:
        data = mat.data
        if not np.all(np.isfinite(data)) or np.any(data < 0.0):
            issues.append(
                ValidationIssue(
                    rule_id="VAL-ADJ-001",
                    category="adjacency",
                    severity="BLOCKING",
                    message="Adjacency matrix contains NaN, Inf, or negative weights.",
                )
            )

    if not adjacency.include_self_loops and num_edges > 0 and mat.shape == (num_edges, num_edges):
        diag_nnz = int(np.count_nonzero(mat.diagonal()))
        if diag_nnz > 0:
            issues.append(
                ValidationIssue(
                    rule_id="VAL-ADJ-004",
                    category="adjacency",
                    severity="BLOCKING",
                    message=f"Adjacency matrix contains {diag_nnz} self-loop(s) while include_self_loops=False.",
                )
            )

    # Validate edge_to_idx / idx_to_edge against actual graph edge IDs
    try:
        segments, expected_e2i, _ = build_canonical_segment_index(graph)
    except ValueError as exc:
        issues.append(
            ValidationIssue(
                rule_id="VAL-ADJ-002",
                category="adjacency",
                severity="BLOCKING",
                message=f"Cannot verify canonical segment index: {exc}",
            )
        )
        segments = []
        expected_e2i = {}

    if expected_e2i:
        if adjacency.edge_to_idx != expected_e2i:
            issues.append(
                ValidationIssue(
                    rule_id="VAL-ADJ-002",
                    category="adjacency",
                    severity="BLOCKING",
                    message="adjacency.edge_to_idx does not match canonical road_id ordering of the graph.",
                )
            )
        expected_i2e = {idx: eid for eid, idx in expected_e2i.items()}
        if adjacency.idx_to_edge != expected_i2e:
            issues.append(
                ValidationIssue(
                    rule_id="VAL-ADJ-002",
                    category="adjacency",
                    severity="BLOCKING",
                    message="adjacency.idx_to_edge does not match inverse of canonical edge_to_idx.",
                )
            )

    # Validate edge_index tensor
    ei = adjacency.edge_index
    if not isinstance(ei, np.ndarray) or ei.ndim != 2 or ei.shape[0] != 2:
        issues.append(
            ValidationIssue(
                rule_id="VAL-ADJ-003",
                category="adjacency",
                severity="BLOCKING",
                message=f"edge_index must be a 2D numpy array of shape (2, E_adj), got {getattr(ei, 'shape', None)}.",
            )
        )
    else:
        if not np.issubdtype(ei.dtype, np.integer):
            issues.append(
                ValidationIssue(
                    rule_id="VAL-ADJ-003",
                    category="adjacency",
                    severity="BLOCKING",
                    message=f"edge_index must have integer dtype, got {ei.dtype}.",
                )
            )
        if ei.shape[1] > 0:
            if int(ei.min()) < 0 or int(ei.max()) >= num_edges:
                issues.append(
                    ValidationIssue(
                        rule_id="VAL-ADJ-003",
                        category="adjacency",
                        severity="BLOCKING",
                        message=f"edge_index contains out-of-bounds indices outside [0, {num_edges - 1}].",
                    )
                )
            pairs = list(zip(ei[0].tolist(), ei[1].tolist()))
            if len(pairs) != len(set(pairs)):
                issues.append(
                    ValidationIssue(
                        rule_id="VAL-ADJ-003",
                        category="adjacency",
                        severity="BLOCKING",
                        message="edge_index contains duplicate (source_idx, target_idx) entries.",
                    )
                )
            if mat.shape == (num_edges, num_edges):
                coo = mat.tocoo()
                mat_pairs = set(zip(coo.row.tolist(), coo.col.tolist()))
                if set(pairs) != mat_pairs:
                    issues.append(
                        ValidationIssue(
                            rule_id="VAL-ADJ-003",
                            category="adjacency",
                            severity="BLOCKING",
                            message="edge_index pairs do not match non-zero entries of sparse adjacency matrix.",
                        )
                    )

    # Topological correspondence check
    if (
        adjacency.mode == "topological"
        and adjacency.directed
        and segments
        and mat.shape == (num_edges, num_edges)
    ):
        expected_pairs: set[Tuple[int, int]] = set()
        by_start: Dict[str, List[int]] = {}
        for i, seg in enumerate(segments):
            by_start.setdefault(seg.u_node_id, []).append(i)
        for i, seg_i in enumerate(segments):
            for j in by_start.get(seg_i.v_node_id, ()):
                if i != j:
                    expected_pairs.add((i, j))
        if adjacency.include_self_loops:
            for i in range(num_edges):
                expected_pairs.add((i, i))

        coo = mat.tocoo()
        actual_pairs = set(zip(coo.row.tolist(), coo.col.tolist()))
        missing_rel = expected_pairs - actual_pairs
        unexpected_rel = actual_pairs - expected_pairs
        if missing_rel:
            issues.append(
                ValidationIssue(
                    rule_id="VAL-ADJ-004",
                    category="adjacency",
                    severity="BLOCKING",
                    message=f"Adjacency matrix is missing {len(missing_rel)} expected topological link(s).",
                )
            )
        if unexpected_rel:
            issues.append(
                ValidationIssue(
                    rule_id="VAL-ADJ-004",
                    category="adjacency",
                    severity="BLOCKING",
                    message=f"Adjacency matrix contains {len(unexpected_rel)} unexpected non-topological link(s).",
                )
            )

    stats["adjacency"] = {
        "validated": True,
        "mode": adjacency.mode,
        "directed": adjacency.directed,
        "matrix_shape": list(mat.shape),
        "nonzero_entries": int(mat.nnz),
        "edge_index_shape": list(ei.shape) if isinstance(ei, np.ndarray) else None,
        "include_self_loops": adjacency.include_self_loops,
    }


def _validate_geometry(
    graph: nx.MultiDiGraph,
    config: TrafficGraphConfig,
    issues: List[ValidationIssue],
    stats: Dict[str, Any],
) -> None:
    graph_crs = str(graph.graph.get("crs", ""))
    if graph_crs != config.crs:
        issues.append(
            ValidationIssue(
                rule_id="VAL-GEO-001",
                category="geometry",
                severity="BLOCKING",
                message=f"Graph CRS '{graph_crs}' does not match configured CRS '{config.crs}'.",
            )
        )

    invalid_coords = 0
    out_of_bounds = 0
    for node_id, attrs in graph.nodes(data=True):
        if "y" not in attrs or "x" not in attrs:
            invalid_coords += 1
            issues.append(
                ValidationIssue(
                    rule_id="VAL-GEO-002",
                    category="geometry",
                    severity="BLOCKING",
                    message=f"Node '{node_id}' is missing 'y'/'x' coordinates.",
                    entity_id=str(node_id),
                )
            )
            continue

        lat = float(attrs["y"])
        lon = float(attrs["x"])
        if not is_valid_wgs84(lat, lon):
            invalid_coords += 1
            issues.append(
                ValidationIssue(
                    rule_id="VAL-GEO-002",
                    category="geometry",
                    severity="BLOCKING",
                    message=f"Node '{node_id}' has invalid WGS84 coordinates ({lat}, {lon}).",
                    entity_id=str(node_id),
                )
            )
            continue

        if config.bounds is not None and not point_in_bounds(lat, lon, config.bounds):
            out_of_bounds += 1
            severity = "BLOCKING" if config.extraction_mode == "bbox" else "WARNING"
            issues.append(
                ValidationIssue(
                    rule_id="VAL-GEO-003",
                    category="geometry",
                    severity=severity,
                    message=f"Node '{node_id}' ({lat}, {lon}) lies outside configured geographical bounds.",
                    entity_id=str(node_id),
                )
            )

    missing_geom = 0
    invalid_geom = 0
    endpoint_mismatch = 0
    endpoint_tol_m = max(config.snapping_tolerance_m, 50.0)

    for u, v, _, attrs in graph.edges(keys=True, data=True):
        eid = str(attrs.get("edge_id", f"{u}->{v}"))
        wkt = attrs.get("geometry_wkt")
        if wkt is None:
            missing_geom += 1
            continue
        if not isinstance(wkt, str) or not wkt.strip():
            invalid_geom += 1
            issues.append(
                ValidationIssue(
                    rule_id="VAL-GEO-004",
                    category="geometry",
                    severity="BLOCKING",
                    message=f"Edge '{eid}' has empty geometry_wkt.",
                    entity_id=eid,
                )
            )
            continue

        try:
            coords = parse_wkt_linestring_coords(wkt)
        except ValueError as exc:
            invalid_geom += 1
            issues.append(
                ValidationIssue(
                    rule_id="VAL-GEO-004",
                    category="geometry",
                    severity="BLOCKING",
                    message=f"Edge '{eid}' has invalid geometry: {exc}",
                    entity_id=eid,
                )
            )
            continue

        if u in graph.nodes and v in graph.nodes and "y" in graph.nodes[u] and "y" in graph.nodes[v]:
            u_lat, u_lon = float(graph.nodes[u]["y"]), float(graph.nodes[u]["x"])
            v_lat, v_lon = float(graph.nodes[v]["y"]), float(graph.nodes[v]["x"])
            if is_valid_wgs84(u_lat, u_lon) and is_valid_wgs84(v_lat, v_lon):
                start_d = haversine_distance_m(u_lat, u_lon, coords[0][1], coords[0][0])
                end_d = haversine_distance_m(v_lat, v_lon, coords[-1][1], coords[-1][0])
                if start_d > endpoint_tol_m or end_d > endpoint_tol_m:
                    endpoint_mismatch += 1
                    issues.append(
                        ValidationIssue(
                            rule_id="VAL-GEO-005",
                            category="geometry",
                            severity="BLOCKING",
                            message=(
                                f"Edge '{eid}' geometry endpoints deviate from node coordinates "
                                f"(start_err={start_d:.1f}m, end_err={end_d:.1f}m > {endpoint_tol_m:.1f}m)."
                            ),
                            entity_id=eid,
                        )
                    )

    if missing_geom > 0:
        issues.append(
            ValidationIssue(
                rule_id="VAL-GEO-004",
                category="geometry",
                severity="WARNING",
                message=f"{missing_geom} edge(s) are missing geometry_wkt.",
            )
        )

    stats["geometry"] = {
        "crs": graph_crs,
        "invalid_node_coordinates": invalid_coords,
        "out_of_bounds_nodes": out_of_bounds,
        "missing_geometries": missing_geom,
        "invalid_geometries": invalid_geom,
        "endpoint_mismatches": endpoint_mismatch,
    }


def _validate_sensor_mappings(
    graph: nx.MultiDiGraph,
    config: TrafficGraphConfig,
    adjacency: Optional[AdjacencyArtifact],
    sensor_mappings: Optional[Sequence[SensorMappingRecord]],
    issues: List[ValidationIssue],
    stats: Dict[str, Any],
) -> None:
    if not sensor_mappings:
        issues.append(
            ValidationIssue(
                rule_id="VAL-SEN-000",
                category="sensor_mapping",
                severity="INFO",
                message=(
                    "No sensor mapping records supplied (sensor coordinates unavailable or not mapped); "
                    "recorded as a documented limitation rather than a graph failure."
                ),
            )
        )
        stats["sensor_mapping"] = {
            "available": False,
            "total_sensors": 0,
            "matched_sensors": 0,
            "unmatched_sensors": 0,
        }
        return

    graph_edge_ids = {
        str(attrs["edge_id"])
        for _, _, _, attrs in graph.edges(keys=True, data=True)
        if attrs.get("edge_id")
    }
    seen_sensors: set[str] = set()
    dup_sensors = 0
    invalid_refs = 0
    over_max_dist = 0
    matched_count = 0
    unmatched_count = 0
    distances: List[float] = []

    for rec in sensor_mappings:
        if rec.sensor_id in seen_sensors:
            dup_sensors += 1
            issues.append(
                ValidationIssue(
                    rule_id="VAL-SEN-001",
                    category="sensor_mapping",
                    severity="BLOCKING",
                    message=f"Duplicate mapping for sensor_id '{rec.sensor_id}'.",
                    entity_id=rec.sensor_id,
                )
            )
        seen_sensors.add(rec.sensor_id)

        if rec.matched:
            matched_count += 1
            if rec.edge_id not in graph_edge_ids:
                invalid_refs += 1
                issues.append(
                    ValidationIssue(
                        rule_id="VAL-SEN-002",
                        category="sensor_mapping",
                        severity="BLOCKING",
                        message=f"Sensor '{rec.sensor_id}' maps to non-existent road edge_id '{rec.edge_id}'.",
                        entity_id=rec.sensor_id,
                    )
                )
            elif adjacency is not None and rec.edge_id in adjacency.edge_to_idx:
                expected_idx = adjacency.edge_to_idx[rec.edge_id]
                if rec.canonical_segment_idx != expected_idx:
                    invalid_refs += 1
                    issues.append(
                        ValidationIssue(
                            rule_id="VAL-SEN-002",
                            category="sensor_mapping",
                            severity="BLOCKING",
                            message=(
                                f"Sensor '{rec.sensor_id}' canonical_segment_idx {rec.canonical_segment_idx} "
                                f"does not match adjacency index {expected_idx} for '{rec.edge_id}'."
                            ),
                            entity_id=rec.sensor_id,
                        )
                    )

            if rec.snap_distance_m is not None:
                distances.append(rec.snap_distance_m)
                if rec.snap_distance_m > config.sensor_mapping.max_snap_distance_m:
                    over_max_dist += 1
                    issues.append(
                        ValidationIssue(
                            rule_id="VAL-SEN-003",
                            category="sensor_mapping",
                            severity="BLOCKING",
                            message=(
                                f"Sensor '{rec.sensor_id}' snap_distance_m={rec.snap_distance_m:.2f}m "
                                f"exceeds max_snap_distance_m={config.sensor_mapping.max_snap_distance_m:.2f}m."
                            ),
                            entity_id=rec.sensor_id,
                        )
                    )
        else:
            unmatched_count += 1

    if unmatched_count > 0:
        sev = "WARNING" if config.sensor_mapping.allow_unmatched_sensors else "BLOCKING"
        issues.append(
            ValidationIssue(
                rule_id="VAL-SEN-004",
                category="sensor_mapping",
                severity=sev,
                message=f"{unmatched_count} sensor(s) could not be mapped within {config.sensor_mapping.max_snap_distance_m}m.",
            )
        )

    stats["sensor_mapping"] = {
        "available": True,
        "total_sensors": len(sensor_mappings),
        "matched_sensors": matched_count,
        "unmatched_sensors": unmatched_count,
        "duplicate_sensors": dup_sensors,
        "invalid_road_references": invalid_refs,
        "over_max_snap_distance": over_max_dist,
        "max_observed_snap_distance_m": max(distances) if distances else None,
        "mean_observed_snap_distance_m": round(sum(distances) / len(distances), 3) if distances else None,
    }


def _validate_ml_compatibility(
    graph: nx.MultiDiGraph,
    adjacency: Optional[AdjacencyArtifact],
    artifact_dir: Optional[Path],
    issues: List[ValidationIssue],
    stats: Dict[str, Any],
) -> None:
    num_edges = graph.number_of_edges()
    indices: List[int] = []
    missing_idx = 0
    for _, _, _, attrs in graph.edges(keys=True, data=True):
        idx = attrs.get("canonical_segment_idx")
        if idx is None or isinstance(idx, bool) or not isinstance(idx, int):
            missing_idx += 1
        else:
            indices.append(idx)

    contiguous_ok = missing_idx == 0 and sorted(indices) == list(range(num_edges))
    if not contiguous_ok:
        issues.append(
            ValidationIssue(
                rule_id="VAL-ML-001",
                category="ml_compatibility",
                severity="BLOCKING",
                message="Graph edges do not carry contiguous canonical_segment_idx values over 0..E-1.",
            )
        )

    missing_artifacts: List[str] = []
    if artifact_dir is not None:
        base = Path(artifact_dir)
        for fname in REQUIRED_ARTIFACT_FILES:
            if not (base / fname).exists():
                missing_artifacts.append(fname)
        if missing_artifacts:
            issues.append(
                ValidationIssue(
                    rule_id="VAL-ML-002",
                    category="ml_compatibility",
                    severity="WARNING",
                    message=f"Missing exported graph artifact(s) in {base}: {missing_artifacts}",
                )
            )

    stats["ml_compatibility"] = {
        "canonical_indices_contiguous": contiguous_ok,
        "adjacency_ready": adjacency is not None and adjacency.matrix.shape == (num_edges, num_edges),
        "missing_artifacts": missing_artifacts,
    }


def validate_road_graph(
    graph: nx.MultiDiGraph,
    config: TrafficGraphConfig,
    adjacency: Optional[AdjacencyArtifact] = None,
    sensor_mappings: Optional[List[SensorMappingRecord]] = None,
    artifact_dir: Optional[Path] = None,
) -> ValidationResult:
    """Validate entities, connectivity, directionality, adjacency, geometry, mappings, and ML readiness (A16)."""
    if not isinstance(graph, nx.MultiDiGraph):
        raise TypeError(f"Expected nx.MultiDiGraph, got {type(graph).__name__}.")

    issues: List[ValidationIssue] = []
    summary: Dict[str, Any] = {}

    _validate_entities(graph, issues, summary)
    _validate_connectivity(graph, issues, summary)
    _validate_directionality(graph, issues, summary)
    _validate_adjacency(graph, adjacency, issues, summary)
    _validate_geometry(graph, config, issues, summary)
    _validate_sensor_mappings(graph, config, adjacency, sensor_mappings, issues, summary)
    _validate_ml_compatibility(graph, adjacency, artifact_dir, issues, summary)

    result = ValidationResult.from_issues(issues=issues, summary=summary)
    logger.info(
        "Validated road graph for '%s': passed=%s, blocking=%d, warnings=%d, info=%d",
        config.region_name,
        result.passed,
        result.blocking_count,
        result.warning_count,
        result.info_count,
    )
    return result
