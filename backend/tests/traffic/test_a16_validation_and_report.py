"""Unit tests for ROADGUARD A16 — Graph Validation and Quality Reporting."""

import json
from pathlib import Path
import tempfile
import unittest

import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse

from backend.app.ml.traffic import (
    AdjacencyArtifact,
    GeoBounds,
    SensorMappingRecord,
    TrafficGraphConfig,
    TrafficGraphPipeline,
    build_road_adjacency,
    build_road_graph,
    determine_validation_status,
    generate_graph_quality_report,
    save_road_adjacency,
    save_road_network,
    validate_road_graph,
)


def _make_config(tmp: Path) -> TrafficGraphConfig:
    return TrafficGraphConfig(
        region_name="A16 Validation Corridor",
        extraction_mode="bbox",
        bounds=GeoBounds(min_lat=34.00, max_lat=34.10, min_lon=-118.30, max_lon=-118.20),
        cache_dir=tmp / "cache",
        output_dir=tmp / "road_network",
    )


def _make_clean_raw_graph(include_disconnected: bool = False) -> nx.MultiDiGraph:
    raw = nx.MultiDiGraph()
    raw.add_node(1, osmid=1, y=34.050, x=-118.260, street_count=2)
    raw.add_node(2, osmid=2, y=34.050, x=-118.250, street_count=3)
    raw.add_node(3, osmid=3, y=34.055, x=-118.240, street_count=2)

    raw.add_edge(
        1, 2, key=0, osmid=101, highway="primary", oneway=False,
        maxspeed="50 km/h", lanes="2", name="Corridor A", length=922.0,
    )
    raw.add_edge(
        2, 3, key=0, osmid=102, highway="primary", oneway=False,
        maxspeed="50 km/h", lanes="2", name="Corridor B", length=1076.0,
    )
    if include_disconnected:
        raw.add_node(10, osmid=10, y=34.060, x=-118.230, street_count=1)
        raw.add_node(11, osmid=11, y=34.062, x=-118.228, street_count=1)
        raw.add_edge(
            10, 11, key=0, osmid=103, highway="secondary", oneway=True,
            maxspeed="40 km/h", lanes="1", name="Detached Spur", length=288.0,
        )
    return raw


class TestA16GraphValidationAndReporting(unittest.TestCase):
    """Test suite covering all A16 validation rules and quality report generation."""

    def test_valid_graph_end_to_end_pipeline_pass(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = _make_config(tmp)
            raw = _make_clean_raw_graph(include_disconnected=False)
            sensors_df = pd.DataFrame(
                [
                    {"sensor_id": "S_101", "latitude": 34.050, "longitude": -118.255},
                    {"sensor_id": "S_102", "latitude": 34.0525, "longitude": -118.245},
                ]
            )

            out = TrafficGraphPipeline(cfg).run(sensors_df=sensors_df, raw_graph=raw)
            self.assertTrue(out.validation.passed)
            self.assertEqual(out.validation.blocking_count, 0)
            self.assertEqual(out.validation.warning_count, 0)
            self.assertEqual(out.report.usability_status, "PASS")

            json_path = out.artifact_paths["graph_quality_report_json"]
            md_path = out.artifact_paths["graph_quality_report_md"]
            self.assertTrue(json_path.exists())
            self.assertTrue(md_path.exists())

            report_json = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(report_json["overall_validation_status"], "PASS")
            self.assertEqual(report_json["counts"]["nodes"], 3)
            self.assertEqual(report_json["counts"]["edges"], 4)
            self.assertTrue(report_json["sensor_mapping"]["available"])
            self.assertEqual(report_json["sensor_mapping"]["matched_sensors"], 2)

    def test_disconnected_components_and_missing_sensors_give_warning_not_fail(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = _make_config(tmp)
            raw = _make_clean_raw_graph(include_disconnected=True)
            out = TrafficGraphPipeline(cfg).run(sensors_df=None, raw_graph=raw)

            self.assertTrue(out.validation.passed)
            self.assertEqual(out.validation.blocking_count, 0)
            self.assertGreater(out.validation.warning_count, 0)
            self.assertEqual(out.report.usability_status, "WARNING")
            self.assertEqual(out.report.component_stats["weakly_connected_components_count"], 2)

    def test_empty_and_duplicate_id_graph_fails(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_config(Path(tmpdir))

            empty_res = validate_road_graph(nx.MultiDiGraph(), cfg)
            self.assertFalse(empty_res.passed)
            self.assertEqual(determine_validation_status(empty_res), "FAIL")

            graph = build_road_graph(_make_clean_raw_graph(), cfg)
            # Corrupt duplicate edge_id
            edges = list(graph.edges(keys=True, data=True))
            first_eid = edges[0][3]["edge_id"]
            u2, v2, k2, _ = edges[1]
            graph[u2][v2][k2]["edge_id"] = first_eid
            graph[u2][v2][k2]["road_id"] = first_eid

            dup_res = validate_road_graph(graph, cfg)
            self.assertFalse(dup_res.passed)
            self.assertIn("VAL-ENT-003", {i.rule_id for i in dup_res.issues if i.severity == "BLOCKING"})
            report = generate_graph_quality_report(graph, dup_res, cfg, save_files=False)
            self.assertEqual(report.usability_status, "FAIL")

    def test_invalid_geometries_and_out_of_bounds_fail(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_config(Path(tmpdir))
            graph = build_road_graph(_make_clean_raw_graph(), cfg)

            # Corrupt one edge geometry & move one node out of bbox
            u, v, k, _ = next(iter(graph.edges(keys=True, data=True)))
            graph[u][v][k]["geometry_wkt"] = "POLYGON ((0 0, 1 0, 1 1, 0 0))"
            graph.nodes["osm_node:3"]["y"] = 35.0  # outside bounds [34.0, 34.1]

            res = validate_road_graph(graph, cfg)
            self.assertFalse(res.passed)
            blocking_rules = {i.rule_id for i in res.issues if i.severity == "BLOCKING"}
            self.assertIn("VAL-GEO-004", blocking_rules)
            self.assertIn("VAL-GEO-003", blocking_rules)

    def test_directionality_inconsistencies_fail(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_config(Path(tmpdir))
            graph = build_road_graph(_make_clean_raw_graph(), cfg)

            # Remove reverse edge of a oneway=False road -> contradiction
            graph.remove_edge("osm_node:2", "osm_node:1", key=0)
            res = validate_road_graph(graph, cfg)
            self.assertFalse(res.passed)
            self.assertIn("VAL-DIR-002", {i.rule_id for i in res.issues if i.severity == "BLOCKING"})

    def test_invalid_adjacency_and_edge_index_fail(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_config(Path(tmpdir))
            graph = build_road_graph(_make_clean_raw_graph(), cfg)
            adj = build_road_adjacency(graph, cfg)

            # Wrong matrix shape + out-of-bounds edge_index
            bad_adj = AdjacencyArtifact(
                matrix=sparse.csr_matrix((2, 2)),
                edge_index=np.array([[0, 99], [1, 0]], dtype=np.int64),
                edge_to_idx=adj.edge_to_idx,
                idx_to_edge=adj.idx_to_edge,
                directed=True,
                mode="topological",
            )
            res = validate_road_graph(graph, cfg, adjacency=bad_adj)
            self.assertFalse(res.passed)
            blocking_rules = {i.rule_id for i in res.issues if i.severity == "BLOCKING"}
            self.assertIn("VAL-ADJ-001", blocking_rules)
            self.assertIn("VAL-ADJ-003", blocking_rules)

    def test_sensor_mapping_inconsistencies_fail(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_config(Path(tmpdir))
            graph = build_road_graph(_make_clean_raw_graph(), cfg)
            adj = build_road_adjacency(graph, cfg)
            valid_eid = next(iter(adj.edge_to_idx.keys()))

            bad_mappings = [
                SensorMappingRecord(
                    sensor_id="S1",
                    edge_id="non_existent_road",
                    canonical_segment_idx=0,
                    snap_distance_m=10.0,
                    matched=True,
                ),
                SensorMappingRecord(
                    sensor_id="S1",  # duplicate sensor_id
                    edge_id=valid_eid,
                    canonical_segment_idx=adj.edge_to_idx[valid_eid],
                    snap_distance_m=999.0,  # exceeds max_snap_distance_m=250.0
                    matched=True,
                ),
            ]
            res = validate_road_graph(graph, cfg, adjacency=adj, sensor_mappings=bad_mappings)
            self.assertFalse(res.passed)
            blocking_rules = {i.rule_id for i in res.issues if i.severity == "BLOCKING"}
            self.assertIn("VAL-SEN-001", blocking_rules)
            self.assertIn("VAL-SEN-002", blocking_rules)
            self.assertIn("VAL-SEN-003", blocking_rules)

    def test_missing_artifacts_flagged_as_warning(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = _make_config(tmp)
            graph = build_road_graph(_make_clean_raw_graph(), cfg)
            adj = build_road_adjacency(graph, cfg)

            out_dir = tmp / "partial_artifacts"
            save_road_network(graph, cfg, output_dir=out_dir)
            # Intentionally skip save_road_adjacency so A15 files are missing
            res = validate_road_graph(graph, cfg, adjacency=adj, artifact_dir=out_dir)
            self.assertIn("VAL-ML-002", {i.rule_id for i in res.issues if i.severity == "WARNING"})
            self.assertGreater(len(res.summary["ml_compatibility"]["missing_artifacts"]), 0)
