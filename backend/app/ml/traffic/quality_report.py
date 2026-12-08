"""Structured graph quality report generation for ROADGUARD A.4 (A16)."""

from dataclasses import asdict, dataclass, field
import logging
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence

import networkx as nx

from .adjacency import AdjacencyArtifact
from .build_network import extract_graph_metadata
from .config import TrafficGraphConfig
from .schemas import GraphMetadata, SensorMappingRecord, ValidationResult
from .utils.io import ensure_dir, save_json

logger = logging.getLogger("roadguard.traffic.quality_report")

ValidationStatusLevel = Literal["PASS", "WARNING", "FAIL"]


@dataclass(frozen=True)
class GraphQualityReport:
    """Structured quality report summarizing A16 validation outcomes."""

    metadata: GraphMetadata
    validation: ValidationResult
    component_stats: Dict[str, Any] = field(default_factory=dict)
    limitations: List[str] = field(default_factory=list)
    usability_status: ValidationStatusLevel = "FAIL"
    report_details: Dict[str, Any] = field(default_factory=dict)
    json_report_path: Optional[Path] = None
    markdown_report_path: Optional[Path] = None


def determine_validation_status(
    validation: ValidationResult,
    limitations: Sequence[str] = (),
) -> ValidationStatusLevel:
    """Determine overall validation status: PASS, WARNING, or FAIL."""
    if not validation.passed or validation.blocking_count > 0:
        return "FAIL"
    if validation.warning_count > 0 or bool(limitations):
        return "WARNING"
    return "PASS"


def _collect_limitations(
    validation: ValidationResult,
    config: TrafficGraphConfig,
) -> List[str]:
    limitations: List[str] = []
    summary = validation.summary

    sen_stats = summary.get("sensor_mapping", {})
    if not sen_stats.get("available"):
        limitations.append(
            "Traffic sensor mapping not performed or sensor coordinates unavailable; "
            "road segments are not yet linked to external sensor IDs."
        )
    elif sen_stats.get("unmatched_sensors", 0) > 0:
        limitations.append(
            f"{sen_stats['unmatched_sensors']} sensor(s) exceeded max_snap_distance_m "
            f"({config.sensor_mapping.max_snap_distance_m}m) and remain unmapped."
        )

    ent_missing = summary.get("entities", {}).get("missing_attribute_counts", {})
    for attr in ("maxspeed_kph", "lanes", "name", "oneway"):
        cnt = ent_missing.get(attr, 0)
        if cnt > 0:
            limitations.append(
                f"{cnt} road segment(s) lack source '{attr}' attribute (preserved as null, not fabricated)."
            )

    conn_stats = summary.get("connectivity", {})
    if conn_stats.get("disconnected_components_count", 0) > 0:
        limitations.append(
            f"Network contains {conn_stats['weakly_connected_components_count']} weakly connected "
            f"components ({conn_stats['disconnected_components_count']} disconnected sub-region(s))."
        )

    return limitations


def _render_markdown_report(details: Dict[str, Any]) -> str:
    meta = details["metadata"]
    counts = details["counts"]
    conn = details["connectivity"]
    dir_stats = details["directionality"]
    adj_stats = details["adjacency"]
    geo_stats = details["geometry"]
    sen_stats = details["sensor_mapping"]
    ent_stats = details["entities"]

    lines: List[str] = [
        f"# ROADGUARD Graph Quality Report — {meta['region_name']}",
        "",
        f"## Overall Validation Status: **{details['overall_validation_status']}**",
        "",
        f"- **Generated At (UTC):** `{meta['created_at_utc']}`",
        f"- **Source:** `{meta['source']}` | **Network Type:** `{meta['network_type']}` | **CRS:** `{meta['crs']}`",
        f"- **Geographical Coverage / Bounds:** `{details['geographical_coverage']['bounds']}` (`mode={details['geographical_coverage']['extraction_mode']}`)",
        f"- **Blocking Errors:** {details['errors_count']} | **Warnings:** {details['warnings_count']}",
        "",
        "## 1. Graph Entity Counts",
        "",
        "| Metric | Count |",
        "|---|---:|",
        f"| Nodes | {counts['nodes']} |",
        f"| Directed Edges | {counts['edges']} |",
        f"| Road Segments | {counts['road_segments']} |",
        f"| Intersections (Complex / Ambiguous) | {counts['intersections']} ({conn.get('complex_intersections_count', 0)} / {conn.get('ambiguous_intersections_count', 0)}) |",
        f"| Duplicate Nodes / Edges | {len(ent_stats.get('duplicate_nodes', []))} / {len(ent_stats.get('duplicate_edges', []))} |",
        f"| Invalid Nodes / Edges | {len(ent_stats.get('invalid_nodes', []))} / {len(ent_stats.get('invalid_edges', []))} |",
        "",
        "## 2. Connectivity & Components",
        "",
        f"- **Weakly Connected Components:** {conn.get('weakly_connected_components_count', 0)} (sizes: `{conn.get('weakly_connected_component_sizes', [])}`)",
        f"- **Strongly Connected Components:** {conn.get('strongly_connected_components_count', 0)} (sizes: `{conn.get('strongly_connected_component_sizes', [])}`)",
        f"- **Disconnected Components:** {conn.get('disconnected_components_count', 0)}",
        f"- **Isolated Nodes:** {conn.get('isolated_nodes_count', 0)}",
        f"- **Self-Loops:** {conn.get('self_loops_count', 0)}",
        "",
        "## 3. Directionality Statistics",
        "",
        f"- **One-way (`oneway=True`):** {dir_stats.get('oneway_true_count', 0)}",
        f"- **Bidirectional (`oneway=False`):** {dir_stats.get('oneway_false_count', 0)}",
        f"- **Missing `oneway`:** {dir_stats.get('oneway_missing_count', 0)}",
        f"- **Missing Reverse Bidirectional Edges:** {dir_stats.get('missing_reverse_bidirectional_edges', 0)}",
        f"- **One-way Reverse Conflicts:** {dir_stats.get('oneway_reverse_way_conflicts', 0)}",
        "",
        "## 4. Adjacency & ML Compatibility",
        "",
        f"- **Adjacency Validated:** {adj_stats.get('validated', False)}",
        f"- **Matrix Shape:** `{adj_stats.get('matrix_shape')}` | **Non-Zero Entries:** {adj_stats.get('nonzero_entries', 0)}",
        f"- **Edge Index Shape:** `{adj_stats.get('edge_index_shape')}`",
        "",
        "## 5. Geometry Validation",
        "",
        f"- **Invalid Node Coordinates:** {geo_stats.get('invalid_node_coordinates', 0)}",
        f"- **Out-of-Bounds Nodes:** {geo_stats.get('out_of_bounds_nodes', 0)}",
        f"- **Missing Geometries:** {geo_stats.get('missing_geometries', 0)}",
        f"- **Invalid Geometries:** {geo_stats.get('invalid_geometries', 0)}",
        f"- **Endpoint Mismatches:** {geo_stats.get('endpoint_mismatches', 0)}",
        "",
        "## 6. Sensor Mapping Statistics",
        "",
        f"- **Available:** {sen_stats.get('available', False)}",
        f"- **Total / Matched / Unmatched:** {sen_stats.get('total_sensors', 0)} / {sen_stats.get('matched_sensors', 0)} / {sen_stats.get('unmatched_sensors', 0)}",
        "",
        "## 7. Errors & Warnings",
        "",
    ]

    if details["errors"]:
        lines.append("### Errors (BLOCKING)")
        for err in details["errors"]:
            lines.append(f"- **[{err['rule_id']}]** ({err['category']}): {err['message']}")
        lines.append("")
    else:
        lines.append("- **Errors:** None")

    if details["warnings"]:
        lines.append("### Warnings")
        for warn in details["warnings"]:
            lines.append(f"- **[{warn['rule_id']}]** ({warn['category']}): {warn['message']}")
        lines.append("")
    else:
        lines.append("- **Warnings:** None")

    lines.extend(["", "## 8. Documented Limitations", ""])
    if details["limitations"]:
        for lim in details["limitations"]:
            lines.append(f"- {lim}")
    else:
        lines.append("- None")

    return "\n".join(lines) + "\n"


def generate_graph_quality_report(
    graph: nx.MultiDiGraph,
    validation: ValidationResult,
    config: TrafficGraphConfig,
    metadata: Optional[GraphMetadata] = None,
    adjacency: Optional[AdjacencyArtifact] = None,
    sensor_mappings: Optional[Sequence[SensorMappingRecord]] = None,
    output_dir: Optional[Path] = None,
    save_files: bool = True,
) -> GraphQualityReport:
    """Assemble and persist structured A16 graph quality reports (JSON + Markdown)."""
    if not isinstance(graph, nx.MultiDiGraph):
        raise TypeError(f"Expected nx.MultiDiGraph, got {type(graph).__name__}.")

    _ = (adjacency, sensor_mappings)  # Captured in validation.summary
    resolved_meta = metadata or extract_graph_metadata(graph, region_name=config.region_name)
    limitations = _collect_limitations(validation, config)
    status = determine_validation_status(validation, limitations=limitations)

    errors = [asdict(i) for i in validation.issues if i.severity == "BLOCKING"]
    warnings = [asdict(i) for i in validation.issues if i.severity == "WARNING"]
    infos = [asdict(i) for i in validation.issues if i.severity == "INFO"]

    summary = validation.summary
    details: Dict[str, Any] = {
        "overall_validation_status": status,
        "geographical_coverage": {
            "region_name": config.region_name,
            "extraction_mode": config.extraction_mode,
            "place_query": config.place_query,
            "bounds": config.bounds.as_tuple() if config.bounds else resolved_meta.bounds,
            "crs": resolved_meta.crs,
        },
        "metadata": asdict(resolved_meta),
        "counts": {
            "nodes": resolved_meta.node_count,
            "edges": resolved_meta.edge_count,
            "road_segments": resolved_meta.road_segment_count,
            "intersections": resolved_meta.intersection_count,
        },
        "entities": summary.get("entities", {}),
        "connectivity": summary.get("connectivity", {}),
        "directionality": summary.get("directionality", {}),
        "adjacency": summary.get("adjacency", {}),
        "geometry": summary.get("geometry", {}),
        "sensor_mapping": summary.get("sensor_mapping", {}),
        "ml_compatibility": summary.get("ml_compatibility", {}),
        "missing_information": summary.get("entities", {}).get("missing_attribute_counts", {}),
        "errors_count": len(errors),
        "warnings_count": len(warnings),
        "info_count": len(infos),
        "errors": errors,
        "warnings": warnings,
        "info": infos,
        "limitations": limitations,
    }

    json_path: Optional[Path] = None
    md_path: Optional[Path] = None
    if save_files:
        base_dir = Path(output_dir) if output_dir is not None else config.region_output_dir()
        reports_dir = ensure_dir(base_dir / "reports")
        json_path = save_json(details, reports_dir / "graph_quality_report.json")
        md_path = reports_dir / "graph_quality_report.md"
        md_path.write_text(_render_markdown_report(details), encoding="utf-8")

    logger.info(
        "Generated graph quality report for '%s': status=%s (errors=%d, warnings=%d)",
        config.region_name,
        status,
        len(errors),
        len(warnings),
    )
    return GraphQualityReport(
        metadata=resolved_meta,
        validation=validation,
        component_stats=summary.get("connectivity", {}),
        limitations=limitations,
        usability_status=status,
        report_details=details,
        json_report_path=json_path,
        markdown_report_path=md_path,
    )
