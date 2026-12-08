"""End-to-end integration tests for the ROADGUARD A.4 pipeline (A14 -> A15 -> A16)."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

import networkx as nx
import numpy as np
import pandas as pd

from backend.app.ml.traffic import (
    GeoBounds,
    PipelineStageError,
    TrafficGraphConfig,
    TrafficGraphPipeline,
    load_sensor_metadata,
)
from backend.app.ml.traffic.pipeline import main as cli_main


def _make_mock_osm_network() -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    g.add_node(1, osmid=1, y=34.050, x=-118.260, street_count=2)
    g.add_node(2, osmid=2, y=34.050, x=-118.250, street_count=3)
    g.add_node(3, osmid=3, y=34.055, x=-118.240, street_count=2)
    g.add_node(4, osmid=4, y=34.045, x=-118.250, street_count=1)

    g.add_edge(
        1, 2, key=0, osmid=101, highway="primary", oneway=False,
        maxspeed="50 km/h", lanes="2", name="Corridor West", length=922.0,
    )
    g.add_edge(
        2, 3, key=0, osmid=102, highway="primary", oneway=False,
        maxspeed="50 km/h", lanes="2", name="Corridor East", length=1076.0,
    )
    g.add_edge(
        2, 4, key=0, osmid=103, highway="secondary", oneway=True,
        maxspeed="40 km/h", lanes="1", name="South Spur", length=556.0,
    )
    return g


class TestA4IntegrationPipeline(unittest.TestCase):
    """Verify A14 -> A15 -> A16 stage integration, caching, CLI, and failure isolation."""

    def test_full_pipeline_with_mocked_osmnx_and_validate_only(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = TrafficGraphConfig(
                region_name="LA Synthetic Corridor",
                extraction_mode="bbox",
                bounds=GeoBounds(min_lat=34.00, max_lat=34.10, min_lon=-118.30, max_lon=-118.20),
                cache_dir=tmp / "cache",
                output_dir=tmp / "road_network",
            )

            sensors_csv = tmp / "sensors.csv"
            pd.DataFrame(
                [
                    {"sensor_id": "773869", "latitude": 34.050, "longitude": -118.255},
                    {"sensor_id": "767541", "latitude": 34.0525, "longitude": -118.245},
                ]
            ).to_csv(sensors_csv, index=False)

            mock_ox = MagicMock()
            mock_ox.graph_from_bbox.return_value = _make_mock_osm_network()

            pipeline = TrafficGraphPipeline(cfg)
            out1 = pipeline.run(sensors_csv=sensors_csv, osmnx_module=mock_ox)

            self.assertEqual(mock_ox.graph_from_bbox.call_count, 1)
            self.assertTrue(out1.validation.passed)
            self.assertEqual(out1.report.usability_status, "PASS")
            self.assertEqual(len(out1.segments), 5)  # 2 bidirectional (4) + 1 one-way (1)
            self.assertEqual(len(out1.intersections), 1)  # node 2
            self.assertEqual(out1.adjacency.matrix.shape, (5, 5))
            self.assertEqual(len(out1.sensor_mappings), 2)

            expected_files = {
                "graphml",
                "road_nodes_geojson",
                "road_segments_geojson",
                "road_segments_csv",
                "intersections_csv",
                "graph_metadata_json",
                "road_adjacency_matrix_npz",
                "road_edge_index_npy",
                "road_edge_attributes_csv",
                "road_segment_index_csv",
                "road_connectivity_json",
                "sensor_road_mapping_csv",
                "graph_quality_report_json",
                "graph_quality_report_md",
            }
            self.assertEqual(set(out1.artifact_paths.keys()), expected_files)
            for path in out1.artifact_paths.values():
                self.assertTrue(path.exists(), f"Missing output artifact: {path}")

            # Re-run uses cached OSMnx network (no second API call) and produces identical matrix/indices
            out2 = pipeline.run(sensors_csv=sensors_csv, osmnx_module=mock_ox)
            self.assertEqual(mock_ox.graph_from_bbox.call_count, 1)
            self.assertEqual(out1.adjacency.edge_to_idx, out2.adjacency.edge_to_idx)
            self.assertTrue(np.array_equal(out1.adjacency.edge_index, out2.adjacency.edge_index))

            # force_refresh=True invokes OSMnx again
            pipeline.run(sensors_csv=sensors_csv, osmnx_module=mock_ox, force_refresh=True)
            self.assertEqual(mock_ox.graph_from_bbox.call_count, 2)

            # Validation-only execution via API and CLI
            val_out = pipeline.validate_existing()
            self.assertTrue(val_out.validation.passed)
            self.assertEqual(val_out.report.usability_status, "PASS")

            exit_code = cli_main(
                [
                    "--validate-only",
                    "--region-name",
                    "LA Synthetic Corridor",
                    "--output-dir",
                    str(cfg.region_output_dir()),
                ]
            )
            self.assertEqual(exit_code, 0)

    def test_null_sensor_coordinates_skipped_gracefully_with_warning_status(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sensors_no_coords = tmp / "sensor_metadata_inventory.csv"
            pd.DataFrame(
                [{"sensor_id": "773869", "latitude": None, "longitude": None}]
            ).to_csv(sensors_no_coords, index=False)

            self.assertIsNone(load_sensor_metadata(sensors_no_coords))

            cfg = TrafficGraphConfig(
                region_name="Null Sensors Test",
                extraction_mode="bbox",
                bounds=GeoBounds(min_lat=34.00, max_lat=34.10, min_lon=-118.30, max_lon=-118.20),
                cache_dir=tmp / "cache",
                output_dir=tmp / "road_network",
            )
            out = TrafficGraphPipeline(cfg).run(
                sensors_csv=sensors_no_coords,
                raw_graph=_make_mock_osm_network(),
            )
            self.assertTrue(out.validation.passed)
            self.assertEqual(out.sensor_mappings, [])
            # Missing sensor coordinates documented as limitation -> WARNING (not FAIL)
            self.assertEqual(out.report.usability_status, "WARNING")

    def test_failed_extraction_stops_dependent_stages_without_partial_outputs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = TrafficGraphConfig(
                region_name="Failing Extraction",
                extraction_mode="bbox",
                bounds=GeoBounds(min_lat=34.00, max_lat=34.10, min_lon=-118.30, max_lon=-118.20),
                cache_dir=tmp / "cache",
                output_dir=tmp / "road_network",
            )
            mock_ox = MagicMock()
            mock_ox.graph_from_bbox.side_effect = TimeoutError("Overpass timeout")

            with self.assertRaises(PipelineStageError) as ctx:
                TrafficGraphPipeline(cfg).run(osmnx_module=mock_ox)

            self.assertEqual(ctx.exception.stage, "A14_acquisition")
            self.assertFalse((cfg.region_output_dir() / "road_graph.graphml").exists())
            self.assertFalse((cfg.region_output_dir() / "reports" / "graph_quality_report.json").exists())

            # Check actual harmonized sensor inventory if present in repository
            repo_sensor_inv = Path("datasets/processed/harmonized/sensor_metadata_inventory.csv")
            if repo_sensor_inv.exists():
                self.assertIsNone(load_sensor_metadata(repo_sensor_inv))
