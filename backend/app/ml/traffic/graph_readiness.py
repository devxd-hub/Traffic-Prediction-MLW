"""Graph readiness audit and architecture evaluation for A21 graph-based forecasting."""

from dataclasses import asdict, dataclass, field
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .adjacency import load_road_adjacency
from .build_network import load_road_network
from .forecasting_config import PROJECT_ROOT
from .validate_graph import REQUIRED_ARTIFACT_FILES

logger = logging.getLogger("roadguard.traffic.graph_readiness")

DEFAULT_ROAD_NETWORK_DIR = PROJECT_ROOT / "datasets" / "processed" / "road_network"
DEFAULT_SENSOR_INVENTORY_PATH = (
    PROJECT_ROOT / "datasets" / "processed" / "harmonized" / "sensor_metadata_inventory.csv"
)


@dataclass(frozen=True)
class GraphReadinessAuditResult:
    """Verified readiness status for A21 spatio-temporal graph forecasting."""

    ready_for_graph_forecasting: bool
    status: str  # "READY" or "BLOCKED"
    checks: Dict[str, bool]
    blocking_reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    sensor_summary: Dict[str, Any] = field(default_factory=dict)
    graph_summary: Dict[str, Any] = field(default_factory=dict)


ARCHITECTURE_COMPARISON: List[Dict[str, str]] = [
    {
        "architecture": "DCRNN (Diffusion Convolutional Recurrent Neural Network)",
        "data_requirements": "Dense (T, N, F) sensor speed series aligned 1:1 with N graph nodes.",
        "graph_requirements": "Directed weighted graph adjacency (forward & backward random-walk transition matrices).",
        "computational_cost": "High on CPU: sequential recurrent steps across sequence length L x graph diffusion.",
        "implementation_complexity": "High (custom DCGRU cells in TensorFlow/Keras).",
        "roadguard_compatibility": "High topological alignment with A15 directed road_adjacency_matrix.npz once sensors map to road IDs.",
    },
    {
        "architecture": "STGCN (Spatio-Temporal Graph Convolutional Network)",
        "data_requirements": "Dense (T, N, F) sensor matrix mapped to N graph nodes.",
        "graph_requirements": "Typically undirected/symmetric normalized Laplacian (requires symmetrizing A15 directed matrix).",
        "computational_cost": "Moderate: 1D temporal convolutions + Chebyshev/GCN spatial convolutions.",
        "implementation_complexity": "Moderate.",
        "roadguard_compatibility": "Partial: undirected assumption discards A15 one-way directional asymmetry unless modified.",
    },
    {
        "architecture": "Graph WaveNet",
        "data_requirements": "Dense (T, N, F) sensor matrix mapped to N graph nodes.",
        "graph_requirements": "Directed forward/backward diffusion matrices + optional learned adaptive adjacency.",
        "computational_cost": "Low-Moderate: parallelizable dilated causal 1D convolutions (no RNN bottleneck on CPU).",
        "implementation_complexity": "Moderate in TensorFlow/Keras.",
        "roadguard_compatibility": "Best fit: uses A15 directed adjacency directly while compensating for unmapped/missing road links via adaptive adjacency.",
    },
]

SELECTED_ARCHITECTURE = {
    "name": "Graph WaveNet",
    "reason": (
        "Graph WaveNet preserves ROADGUARD's A15 directed road-network adjacency via bidirectional "
        "diffusion transitions, avoids slow sequential RNN unrolling on CPU by using dilated causal "
        "temporal convolutions, and introduces a learned adaptive adjacency term that compensates for "
        "imperfect/missing real-world road links once sensor GPS coordinates become available."
    ),
}


def audit_graph_forecasting_readiness(
    road_network_dir: Path = DEFAULT_ROAD_NETWORK_DIR,
    sensor_inventory_path: Path = DEFAULT_SENSOR_INVENTORY_PATH,
    region_subdir: Optional[str] = None,
) -> GraphReadinessAuditResult:
    """Verify whether real A14/A15/A16 artifacts and aligned sensor mappings support A21 training."""
    base_graph_dir = Path(road_network_dir)
    target_graph_dir = base_graph_dir / region_subdir if region_subdir else base_graph_dir
    sensor_path = Path(sensor_inventory_path)

    checks: Dict[str, bool] = {
        "graph_exists": False,
        "graph_validation_passed": False,
        "road_ids_stable": False,
        "canonical_ordering_verified": False,
        "adjacency_dimensions_valid": False,
        "edge_index_valid": False,
        "sensor_coordinates_available": False,
        "sensor_mappings_verified": False,
        "temporal_alignment_feasible": False,
    }
    blocking_reasons: List[str] = []
    warnings: List[str] = []
    sensor_summary: Dict[str, Any] = {}
    graph_summary: Dict[str, Any] = {}

    # 1. Inspect sensor metadata inventory
    if not sensor_path.exists():
        blocking_reasons.append(f"Sensor metadata inventory missing: {sensor_path}")
    else:
        s_df = pd.read_csv(sensor_path)
        lat_non_null = int(s_df["latitude"].notna().sum()) if "latitude" in s_df.columns else 0
        lon_non_null = int(s_df["longitude"].notna().sum()) if "longitude" in s_df.columns else 0
        road_non_null = int(s_df["road_id"].notna().sum()) if "road_id" in s_df.columns else 0
        edge_non_null = (
            int(s_df["graph_edge_id"].notna().sum()) if "graph_edge_id" in s_df.columns else 0
        )
        sensor_summary = {
            "total_sensors": int(len(s_df)),
            "by_dataset": s_df["dataset_id"].value_counts().to_dict()
            if "dataset_id" in s_df.columns
            else {},
            "sensors_with_coordinates": min(lat_non_null, lon_non_null),
            "sensors_with_road_id": road_non_null,
            "sensors_with_graph_edge_id": edge_non_null,
        }
        if lat_non_null > 0 and lon_non_null > 0:
            checks["sensor_coordinates_available"] = True
        else:
            blocking_reasons.append(
                "No sensor GPS coordinates (latitude/longitude) exist in "
                f"{sensor_path.name} (0/{len(s_df)} sensors geocoded); "
                "METR-LA and PEMS-BAY sensors cannot be snapped to road segments."
            )

    # 2. Inspect A14/A15/A16 road graph artifacts
    graphml_path = target_graph_dir / "road_graph.graphml"
    if not target_graph_dir.exists() or not graphml_path.exists():
        blocking_reasons.append(
            f"Constructed A14 road graph not found at {target_graph_dir} "
            "(live OSMnx road extraction for METR-LA / PEMS-BAY has not been executed)."
        )
    else:
        checks["graph_exists"] = True
        missing_files = [
            f for f in REQUIRED_ARTIFACT_FILES if not (target_graph_dir / f).exists()
        ]
        if missing_files:
            blocking_reasons.append(
                f"Missing required A14/A15 artifacts in {target_graph_dir}: {missing_files}"
            )

        # Check A16 validation report
        q_report_path = target_graph_dir / "reports" / "graph_quality_report.json"
        if q_report_path.exists():
            q_report = json.loads(q_report_path.read_text(encoding="utf-8"))
            status = q_report.get("overall_validation_status", "FAIL")
            errors_cnt = int(q_report.get("errors_count", 1))
            if status in ("PASS", "WARNING") and errors_cnt == 0:
                checks["graph_validation_passed"] = True
            else:
                blocking_reasons.append(
                    f"A16 graph validation did not pass critical checks (status={status}, errors={errors_cnt})."
                )
        else:
            blocking_reasons.append(f"A16 graph quality report missing: {q_report_path}")

        # Verify graph, adjacency matrix, canonical ordering, and edge_index
        try:
            graph = load_road_network(graphml_path)
            n_edges = graph.number_of_edges()
            edge_ids = [
                str(attrs.get("edge_id", "")) for _, _, _, attrs in graph.edges(keys=True, data=True)
            ]
            if n_edges > 0 and all(edge_ids) and len(edge_ids) == len(set(edge_ids)):
                checks["road_ids_stable"] = True
            else:
                blocking_reasons.append("Graph edge_ids are missing or contain duplicates.")

            if not missing_files:
                adj_bundle = load_road_adjacency(target_graph_dir)
                mat = adj_bundle["matrix"]
                ei = adj_bundle["edge_index"]
                seg_df = adj_bundle["segment_index"]

                expected_sorted = sorted(edge_ids)
                actual_sorted = seg_df["road_id"].astype(str).tolist()
                expected_idx = list(range(n_edges))
                actual_idx = seg_df["canonical_segment_idx"].astype(int).tolist()
                if actual_sorted == expected_sorted and actual_idx == expected_idx:
                    checks["canonical_ordering_verified"] = True
                else:
                    blocking_reasons.append(
                        "road_segment_index.csv ordering does not match canonical sorted road_ids."
                    )

                if mat.shape == (n_edges, n_edges):
                    checks["adjacency_dimensions_valid"] = True
                else:
                    blocking_reasons.append(
                        f"Adjacency matrix shape {mat.shape} mismatches graph edge count ({n_edges}, {n_edges})."
                    )

                if (
                    isinstance(ei, np.ndarray)
                    and ei.ndim == 2
                    and ei.shape[0] == 2
                    and np.issubdtype(ei.dtype, np.integer)
                    and (ei.shape[1] == 0 or (int(ei.min()) >= 0 and int(ei.max()) < n_edges))
                ):
                    checks["edge_index_valid"] = True
                else:
                    blocking_reasons.append("road_edge_index.npy has invalid shape, dtype, or out-of-bounds indices.")

                graph_summary = {
                    "nodes": graph.number_of_nodes(),
                    "edges": n_edges,
                    "adjacency_shape": list(mat.shape),
                    "adjacency_nnz": int(mat.nnz),
                }

                # Check persisted sensor_road_mapping.csv correspondence
                mapping_csv = target_graph_dir / "sensor_road_mapping.csv"
                if mapping_csv.exists():
                    m_df = pd.read_csv(mapping_csv)
                    matched = m_df[m_df["matched"] == True]  # noqa: E712
                    valid_roads = set(edge_ids)
                    if len(matched) > 0 and set(matched["road_id"].astype(str)).issubset(valid_roads):
                        checks["sensor_mappings_verified"] = True
                        checks["temporal_alignment_feasible"] = True
                    else:
                        blocking_reasons.append(
                            "sensor_road_mapping.csv contains zero matched sensors or invalid road_id references."
                        )
                else:
                    blocking_reasons.append(
                        f"Sensor-to-road mapping file missing: {mapping_csv}"
                    )
        except Exception as exc:
            blocking_reasons.append(f"Failed to load/verify graph artifacts: {exc}")

    ready = all(checks.values()) and not blocking_reasons
    status = "READY" if ready else "BLOCKED"
    logger.info("A21 graph readiness audit completed: status=%s, blockers=%d", status, len(blocking_reasons))

    return GraphReadinessAuditResult(
        ready_for_graph_forecasting=ready,
        status=status,
        checks=checks,
        blocking_reasons=blocking_reasons,
        warnings=warnings,
        sensor_summary=sensor_summary,
        graph_summary=graph_summary,
    )
