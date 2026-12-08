"""End-to-end A.4 pipeline orchestrator connecting A14 -> A15 -> A16.

Supports full execution (extraction -> graph construction -> adjacency -> sensor mapping
-> validation -> quality reporting) as well as validation-only runs against persisted
A14/A15 artifacts.
"""

import argparse
from dataclasses import dataclass, field
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence

import networkx as nx
import pandas as pd

from .adjacency import (
    AdjacencyArtifact,
    build_canonical_segment_index,
    build_road_adjacency,
    load_road_adjacency,
    save_road_adjacency,
)
from .build_network import (
    build_road_graph,
    extract_intersections,
    extract_road_network,
    extract_road_segments,
    load_road_network,
    save_road_network,
)
from .config import (
    GeoBounds,
    TrafficGraphConfig,
    load_traffic_graph_config,
)
from .quality_report import GraphQualityReport, generate_graph_quality_report
from .schemas import IntersectionRecord, RoadEdgeRecord, SensorMappingRecord, ValidationResult
from .sensor_mapping import map_sensors_to_road_network, save_sensor_mappings
from .utils.ids import normalize_sensor_id
from .validate_graph import validate_road_graph

logger = logging.getLogger("roadguard.traffic.pipeline")


class PipelineStageError(RuntimeError):
    """Raised when a specific A.4 pipeline stage fails."""

    def __init__(self, stage: str, message: str) -> None:
        self.stage = stage
        super().__init__(f"[{stage}] {message}")


@dataclass
class TrafficGraphPipelineOutput:
    """Output bundle produced by the A.4 road-network graph pipeline."""

    graph: nx.MultiDiGraph
    segments: List[RoadEdgeRecord]
    intersections: List[IntersectionRecord]
    adjacency: AdjacencyArtifact
    sensor_mappings: List[SensorMappingRecord]
    validation: ValidationResult
    report: GraphQualityReport
    artifact_paths: Dict[str, Path] = field(default_factory=dict)


def load_sensor_metadata(sensors_csv: Path) -> Optional[pd.DataFrame]:
    """Load sensor metadata CSV if available and containing non-null coordinates.

    Returns `None` with a warning when coordinate columns are missing or all null,
    preventing fabricated sensor coordinates.
    """
    path = Path(sensors_csv)
    if not path.exists():
        logger.warning("Sensor metadata file not found: %s (skipping sensor mapping)", path)
        return None

    df = pd.read_csv(path)
    lat_col = next((c for c in ("latitude", "lat") if c in df.columns), None)
    lon_col = next((c for c in ("longitude", "lon", "lng") if c in df.columns), None)
    if lat_col is None or lon_col is None:
        logger.warning(
            "Sensor metadata %s has no latitude/longitude columns (skipping sensor mapping).",
            path,
        )
        return None

    valid_coords = df[lat_col].notna() & df[lon_col].notna()
    if not valid_coords.any():
        logger.warning(
            "Sensor metadata %s contains zero populated coordinates (skipping sensor mapping).",
            path,
        )
        return None

    return df.loc[valid_coords].copy().reset_index(drop=True)


def _load_persisted_sensor_mappings(mapping_csv: Path) -> List[SensorMappingRecord]:
    if not mapping_csv.exists():
        return []
    df = pd.read_csv(mapping_csv)
    records: List[SensorMappingRecord] = []
    for _, row in df.iterrows():
        matched = bool(row.get("matched", False))
        raw_idx = row.get("canonical_segment_idx")
        idx = int(raw_idx) if pd.notna(raw_idx) else None
        raw_dist = row.get("snap_distance_m")
        dist = float(raw_dist) if pd.notna(raw_dist) else None
        raw_lat = row.get("sensor_lat")
        raw_lon = row.get("sensor_lon")
        records.append(
            SensorMappingRecord(
                sensor_id=normalize_sensor_id(row["sensor_id"]),
                edge_id=str(row["road_id"]) if pd.notna(row.get("road_id")) else None,
                canonical_segment_idx=idx,
                snap_distance_m=dist,
                sensor_lat=float(raw_lat) if pd.notna(raw_lat) else None,
                sensor_lon=float(raw_lon) if pd.notna(raw_lon) else None,
                matched=matched,
                match_note=str(row["match_note"]) if pd.notna(row.get("match_note")) else None,
            )
        )
    return records


class TrafficGraphPipeline:
    """Coordinator connecting A14 construction, A15 adjacency/mapping, and A16 validation."""

    def __init__(self, config: TrafficGraphConfig) -> None:
        self.config = config

    def run(
        self,
        sensors_df: Optional[pd.DataFrame] = None,
        sensors_csv: Optional[Path] = None,
        raw_graph: Optional[nx.MultiDiGraph] = None,
        osmnx_module: Any = None,
        force_refresh: bool = False,
        save_artifacts: bool = True,
        output_dir: Optional[Path] = None,
    ) -> TrafficGraphPipelineOutput:
        """Execute A14 -> A15 -> A16 stages sequentially."""
        logger.info("Starting ROADGUARD A.4 pipeline for region='%s'", self.config.region_name)

        # Stage 1-2: Acquire or load cached raw network
        try:
            if raw_graph is not None:
                acquired = raw_graph
            else:
                acquired = extract_road_network(
                    self.config,
                    force_refresh=force_refresh,
                    osmnx_module=osmnx_module,
                )
        except Exception as exc:
            logger.error("Stage 'A14_acquisition' failed: %s", exc)
            raise PipelineStageError("A14_acquisition", str(exc)) from exc

        # Stage 3-5: Construct road graph and extract segments & intersections
        try:
            graph = build_road_graph(raw_graph=acquired, config=self.config)
            segments = extract_road_segments(graph)
            intersections = extract_intersections(graph)
        except Exception as exc:
            logger.error("Stage 'A14_construction' failed: %s", exc)
            raise PipelineStageError("A14_construction", str(exc)) from exc

        # Stage 6-8: Canonical segment indexing and adjacency construction
        try:
            adjacency = build_road_adjacency(graph, self.config)
        except Exception as exc:
            logger.error("Stage 'A15_adjacency' failed: %s", exc)
            raise PipelineStageError("A15_adjacency", str(exc)) from exc

        # Stage 9-10: Load optional sensor metadata and map onto road segments
        resolved_sensors = sensors_df
        if resolved_sensors is None and sensors_csv is not None:
            resolved_sensors = load_sensor_metadata(sensors_csv)

        sensor_mappings: List[SensorMappingRecord] = []
        if resolved_sensors is not None:
            try:
                sensor_mappings = map_sensors_to_road_network(graph, resolved_sensors, self.config)
            except Exception as exc:
                logger.error("Stage 'A15_sensor_mapping' failed: %s", exc)
                raise PipelineStageError("A15_sensor_mapping", str(exc)) from exc

        # Save A14/A15 outputs before A16 artifact verification
        target_dir = Path(output_dir) if output_dir is not None else self.config.region_output_dir()
        artifact_paths: Dict[str, Path] = {}
        if save_artifacts:
            try:
                artifact_paths.update(save_road_network(graph, self.config, output_dir=target_dir))
                artifact_paths.update(save_road_adjacency(adjacency, self.config, output_dir=target_dir))
                if sensor_mappings:
                    artifact_paths["sensor_road_mapping_csv"] = save_sensor_mappings(
                        sensor_mappings, target_dir
                    )
            except Exception as exc:
                logger.error("Stage 'artifact_export' failed: %s", exc)
                raise PipelineStageError("artifact_export", str(exc)) from exc

        # Stage 11-14: Validate graph, adjacency, sensor mappings, and generate quality report
        try:
            validation = validate_road_graph(
                graph=graph,
                config=self.config,
                adjacency=adjacency,
                sensor_mappings=sensor_mappings,
                artifact_dir=target_dir if save_artifacts else None,
            )
            report = generate_graph_quality_report(
                graph=graph,
                validation=validation,
                config=self.config,
                adjacency=adjacency,
                sensor_mappings=sensor_mappings,
                output_dir=target_dir,
                save_files=save_artifacts,
            )
        except Exception as exc:
            logger.error("Stage 'A16_validation' failed: %s", exc)
            raise PipelineStageError("A16_validation", str(exc)) from exc

        if report.json_report_path is not None:
            artifact_paths["graph_quality_report_json"] = report.json_report_path
        if report.markdown_report_path is not None:
            artifact_paths["graph_quality_report_md"] = report.markdown_report_path

        logger.info(
            "Completed ROADGUARD A.4 pipeline for '%s': status=%s (blocking=%d, warnings=%d)",
            self.config.region_name,
            report.usability_status,
            validation.blocking_count,
            validation.warning_count,
        )
        return TrafficGraphPipelineOutput(
            graph=graph,
            segments=segments,
            intersections=intersections,
            adjacency=adjacency,
            sensor_mappings=sensor_mappings,
            validation=validation,
            report=report,
            artifact_paths=artifact_paths,
        )

    def validate_existing(
        self,
        artifact_dir: Optional[Path] = None,
        save_report: bool = True,
    ) -> TrafficGraphPipelineOutput:
        """Run A16 validation and quality reporting on previously saved A14/A15 artifacts."""
        target_dir = Path(artifact_dir) if artifact_dir is not None else self.config.region_output_dir()
        logger.info("Running validation-only mode on artifacts in %s", target_dir)

        try:
            graph = load_road_network(target_dir / "road_graph.graphml")
            segments = extract_road_segments(graph)
            intersections = extract_intersections(graph)
        except Exception as exc:
            logger.error("Stage 'validate_only_load_graph' failed: %s", exc)
            raise PipelineStageError("validate_only_load_graph", str(exc)) from exc

        try:
            loaded_adj = load_road_adjacency(target_dir)
            _, edge_to_idx, idx_to_edge = build_canonical_segment_index(graph)
            conn_cfg = loaded_adj["connectivity"].get("configuration", {})
            adjacency = AdjacencyArtifact(
                matrix=loaded_adj["matrix"],
                edge_index=loaded_adj["edge_index"],
                edge_to_idx=edge_to_idx,
                idx_to_edge=idx_to_edge,
                segments=segments,
                connectivity_summary=loaded_adj["connectivity"],
                directed=bool(conn_cfg.get("directed", self.config.adjacency.directed)),
                mode=str(conn_cfg.get("mode", self.config.adjacency.mode)),
                include_self_loops=bool(
                    conn_cfg.get("include_self_loops", self.config.adjacency.include_self_loops)
                ),
            )
        except Exception as exc:
            logger.error("Stage 'validate_only_load_adjacency' failed: %s", exc)
            raise PipelineStageError("validate_only_load_adjacency", str(exc)) from exc

        sensor_mappings = _load_persisted_sensor_mappings(target_dir / "sensor_road_mapping.csv")

        validation = validate_road_graph(
            graph=graph,
            config=self.config,
            adjacency=adjacency,
            sensor_mappings=sensor_mappings,
            artifact_dir=target_dir,
        )
        report = generate_graph_quality_report(
            graph=graph,
            validation=validation,
            config=self.config,
            adjacency=adjacency,
            sensor_mappings=sensor_mappings,
            output_dir=target_dir,
            save_files=save_report,
        )
        artifact_paths: Dict[str, Path] = {}
        if report.json_report_path is not None:
            artifact_paths["graph_quality_report_json"] = report.json_report_path
        if report.markdown_report_path is not None:
            artifact_paths["graph_quality_report_md"] = report.markdown_report_path

        return TrafficGraphPipelineOutput(
            graph=graph,
            segments=segments,
            intersections=intersections,
            adjacency=adjacency,
            sensor_mappings=sensor_mappings,
            validation=validation,
            report=report,
            artifact_paths=artifact_paths,
        )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ROADGUARD A.4 Road Network & Graph Preparation Pipeline (A14 -> A15 -> A16)"
    )
    parser.add_argument("--config", type=Path, help="Path to JSON TrafficGraphConfig file.")
    parser.add_argument("--region-name", type=str, default="default_region", help="Region name.")
    parser.add_argument("--place", type=str, help="OSMnx place query (place extraction mode).")
    parser.add_argument(
        "--bbox",
        type=float,
        nargs=4,
        metavar=("MIN_LAT", "MAX_LAT", "MIN_LON", "MAX_LON"),
        help="WGS84 bounding box coordinates.",
    )
    parser.add_argument("--output-dir", type=Path, help="Output directory for graph artifacts.")
    parser.add_argument("--cache-dir", type=Path, help="Cache directory for raw OSMnx graphs.")
    parser.add_argument("--sensors-csv", type=Path, help="Optional sensor location CSV.")
    parser.add_argument("--force-refresh", action="store_true", help="Bypass OSMnx cache.")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate existing artifacts in --output-dir without re-extracting.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for running or validating the ROADGUARD A.4 pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    overrides: Dict[str, Any] = {}
    if args.config is None:
        overrides["region_name"] = args.region_name
        if args.bbox is not None:
            overrides["extraction_mode"] = "bbox"
            overrides["bounds"] = GeoBounds(*args.bbox)
        elif args.place:
            overrides["extraction_mode"] = "place"
            overrides["place_query"] = args.place
        elif args.validate_only:
            overrides["extraction_mode"] = "place"
            overrides["place_query"] = args.region_name
        else:
            parser.error("Provide --config, --place, --bbox, or --validate-only.")

    if args.cache_dir is not None:
        overrides["cache_dir"] = args.cache_dir
    if args.output_dir is not None:
        overrides["output_dir"] = args.output_dir

    config = load_traffic_graph_config(config_path=args.config, overrides=overrides or None)
    pipeline = TrafficGraphPipeline(config)

    try:
        if args.validate_only:
            out = pipeline.validate_existing(artifact_dir=args.output_dir)
        else:
            out = pipeline.run(
                sensors_csv=args.sensors_csv,
                force_refresh=args.force_refresh,
                output_dir=args.output_dir,
            )
    except PipelineStageError as exc:
        logger.error("Pipeline failed: %s", exc)
        return 1

    return 0 if out.validation.passed else 2


if __name__ == "__main__":
    sys.exit(main())
