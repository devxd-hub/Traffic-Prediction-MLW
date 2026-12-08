"""Unit tests for ROADGUARD A21 — Graph Readiness Audit and Architecture Selection."""

import json
from pathlib import Path
import tempfile
import unittest

import networkx as nx
import numpy as np
import pandas as pd

from backend.app.ml.traffic import (
    GeoBounds,
    TrafficGraphConfig,
    TrafficGraphPipeline,
    audit_graph_forecasting_readiness,
)
from training.traffic.audit_graph_forecasting import run_graph_readiness_audit


def _make_sample_osm_graph() -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    g.add_node(1, osmid=1, y=34.050, x=-118.260, street_count=2)
    g.add_node(2, osmid=2, y=34.050, x=-118.250, street_count=3)
    g.add_node(3, osmid=3, y=34.055, x=-118.240, street_count=2)
    g.add_edge(1, 2, key=0, osmid=101, highway="primary", oneway=False, maxspeed="50 km/h", lanes="2", name="Rd A", length=922.0)
    g.add_edge(2, 3, key=0, osmid=102, highway="primary", oneway=False, maxspeed="50 km/h", lanes="2", name="Rd B", length=1076.0)
    return g


class TestA21GraphReadiness(unittest.TestCase):
    """Test graph readiness checks in blocked, ready, and misaligned states."""

    def test_actual_repo_state_is_honestly_blocked(self):
        audit = audit_graph_forecasting_readiness()
        self.assertFalse(audit.ready_for_graph_forecasting)
        self.assertEqual(audit.status, "BLOCKED")
        self.assertFalse(audit.checks["graph_exists"])
        self.assertFalse(audit.checks["sensor_coordinates_available"])
        self.assertGreaterEqual(len(audit.blocking_reasons), 2)

    def test_ready_state_passes_with_verified_a14_a15_a16_and_sensor_mappings(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = TrafficGraphConfig(
                region_name="Synthetic LA",
                extraction_mode="bbox",
                bounds=GeoBounds(min_lat=34.00, max_lat=34.10, min_lon=-118.30, max_lon=-118.20),
                cache_dir=tmp / "cache",
                output_dir=tmp / "road_network",
            )
            sensors_df = pd.DataFrame(
                [
                    {"sensor_id": "773869", "latitude": 34.050, "longitude": -118.255},
                    {"sensor_id": "767541", "latitude": 34.0525, "longitude": -118.245},
                ]
            )
            out = TrafficGraphPipeline(cfg).run(sensors_df=sensors_df, raw_graph=_make_sample_osm_graph())
            self.assertTrue(out.validation.passed)

            sensor_inv = tmp / "sensor_metadata_inventory.csv"
            pd.DataFrame(
                [
                    {
                        "dataset_id": "metr_la",
                        "sensor_id": m.sensor_id,
                        "latitude": m.sensor_lat,
                        "longitude": m.sensor_lon,
                        "road_id": m.edge_id,
                        "graph_edge_id": m.edge_id,
                    }
                    for m in out.sensor_mappings
                ]
            ).to_csv(sensor_inv, index=False)

            audit = audit_graph_forecasting_readiness(
                road_network_dir=tmp / "road_network",
                sensor_inventory_path=sensor_inv,
                region_subdir="synthetic_la",
            )
            self.assertTrue(audit.ready_for_graph_forecasting)
            self.assertEqual(audit.status, "READY")
            self.assertTrue(all(audit.checks.values()))

            # Corrupt edge_index -> readiness must drop back to BLOCKED
            np.save(cfg.region_output_dir() / "road_edge_index.npy", np.array([[0, 999], [1, 0]], dtype=np.int64))
            bad_audit = audit_graph_forecasting_readiness(
                road_network_dir=tmp / "road_network",
                sensor_inventory_path=sensor_inv,
                region_subdir="synthetic_la",
            )
            self.assertFalse(bad_audit.ready_for_graph_forecasting)
            self.assertFalse(bad_audit.checks["edge_index_valid"])

    def test_report_generation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            res = run_graph_readiness_audit(reports_dir=tmp / "reports")
            self.assertTrue(Path(res["graph_readiness_audit_json"]).exists())
            self.assertTrue(Path(res["graph_forecasting_report_md"]).exists())
            data = json.loads(Path(res["graph_readiness_audit_json"]).read_text(encoding="utf-8"))
            self.assertEqual(data["audit"]["status"], "BLOCKED")
            self.assertEqual(data["selected_architecture"]["name"], "Graph WaveNet")
